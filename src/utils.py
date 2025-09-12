# -*- coding: utf-8 -*-
"""
utils.py
统一使用 config.project_config 的配置项（模型名、缓存路径、检索参数等），
不再在本文件中写死默认值。
"""

import os
import re
import json
import math
import time
import random
import sqlite3
import hashlib
from typing import List, Dict, Tuple, Any, Optional

import numpy as np
import pandas as pd
from langchain.prompts import ChatPromptTemplate

# ===================== 配置 =====================
try:
    # 要求 config.py 中定义 project_config，并包含下述字段：
    # llm_model, embedding_model, embedding_cache_path, few_shot_k,
    # use_hybrid_retrieval, retrieval_hybrid_alpha, embedding_batch_size,
    # max_schema_tables, refinement_rounds, limit_rows_for_check,
    # temperature, top_p, schema_excel_path, db_sqlite_url, show_alias_top
    from config import project_config
except Exception:
    # 兜底：仅用于防止导入失败时崩溃；实际工程应保证 config 可用
    class _Cfg:
        llm_model = "qwen3-8b"
        embedding_model = "Qwen/Qwen3-Embedding-0.6B"
        embedding_cache_path = os.path.join("result", "embed_cache.jsonl")
        few_shot_k = 4
        use_hybrid_retrieval = True
        retrieval_hybrid_alpha = 0.8
        embedding_batch_size = 64
        max_schema_tables = 6
        refinement_rounds = 2
        limit_rows_for_check = 3
        temperature = 0.3
        top_p = 0.7
        schema_excel_path = os.path.join("data", "表结构.xlsx")
        db_sqlite_url = os.path.join("data", "data.db")
        show_alias_top = 30
    project_config = _Cfg()

# ===================== 旧接口兼容（保留） =====================
def create_sql_template():
    return ChatPromptTemplate.from_template(
        "你是一个只负责生成 SQLite 语句的助手。你必须严格按照用户的需求，仅输出 SQLite 语句本身，不包含任何解释、注释或多余内容。所有输出都必须是完整的 SQLite 语句\n"
        "请参考例子生成能在以下数据库中执行成功的SQLite代码,不要有多余备注和假设!\n"
        "数据库：{db}\n\n"
        "问题：{q}\n"
        "SQLite语句：\n"
    )

def process_sql_answer(answer: str) -> str:
    """清洗模型输出，仅保留一条以分号结尾的 SELECT 语句。"""
    if not isinstance(answer, str):
        answer = str(answer)
    s = answer.strip()
    s = s.replace("```sql", "").replace("```", "").strip("`").strip()
    m = re.search(r"(SELECT\b.*?;)", s, flags=re.S | re.I)
    if m:
        s = m.group(1)
    if not s.endswith(";"):
        s += ";"
    return s

# ===================== 轻量分词/IDF =====================
def _tokenize(s: str) -> List[str]:
    s = re.sub(r"[^\w\u4e00-\u9fa5]+", " ", str(s).lower())
    return [t for t in s.split() if t]

def _idf(all_docs_tokens: List[List[str]]) -> Dict[str, float]:
    N = len(all_docs_tokens)
    df = {}
    for toks in all_docs_tokens:
        for w in set(toks):
            df[w] = df.get(w, 0) + 1
    return {w: math.log((N + 1) / (c + 0.5)) for w, c in df.items()}

def _sim_idf_overlap(q_toks: List[str], d_toks: List[str], idf: Dict[str, float]) -> float:
    return sum(idf.get(w, 0.0) for w in (set(q_toks) & set(d_toks)))

# ===================== 嵌入：缓存 + 退避重试 =====================
try:
    # model/ai_loader.py 应暴露 embed_client（与对话同 base_url：/llm/v1；端点 POST /llm/v1/embeddings）
    from model.ai_loader import embed_client
except Exception:
    embed_client = None  # 允许缺省，运行到用到时再报错/回退

class _EmbedCache:
    """简单 JSONL 缓存：key= model:sha256(text) -> 向量(list[float])"""
    def __init__(self, path: str, model_name: str):
        self.path = path
        self.model = model_name
        self.mem: Dict[str, List[float]] = {}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        kv = json.loads(line)
                        self.mem[kv["k"]] = kv["v"]
                    except Exception:
                        continue

    def _key(self, text: str) -> str:
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{self.model}:{h}"

    def get(self, text: str) -> Optional[List[float]]:
        return self.mem.get(self._key(text))

    def put(self, text: str, vec: List[float]):
        k = self._key(text)
        if k in self.mem:
            return
        self.mem[k] = vec
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": vec}) + "\n")

def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / n

def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b / (np.linalg.norm(b) + 1e-12)

def _embed_texts(texts: List[str],
                 model_name: str,
                 batch_size: int,
                 cache: Optional[_EmbedCache],
                 max_retries: int = 6,
                 base_sleep: float = 0.8) -> np.ndarray:
    """
    批量生成文本向量（官方 /llm/v1/embeddings），带缓存 + 指数退避。失败抛异常给上层回退到 IDF。
    所有参数（模型名/批大小/缓存路径）均由 config 提供。
    """
    if embed_client is None:
        raise RuntimeError("embed_client 未初始化")

    # 命中缓存与候选批次
    vecs: List[Optional[np.ndarray]] = []
    to_query, idx_map = [], {}
    for i, t in enumerate(texts):
        v = cache.get(t) if cache else None
        if v is None:
            idx_map[i] = len(to_query)
            to_query.append(t)
            vecs.append(None)
        else:
            vecs.append(np.array(v, dtype="float32"))

    # 若全命中缓存
    if not to_query:
        return np.stack(vecs, axis=0) if vecs else np.zeros((0, 0), dtype="float32")

    # 调接口补齐（带重试）
    last_err = None
    for st in range(0, len(to_query), batch_size):
        batch = to_query[st: st + batch_size]
        delay = base_sleep
        for attempt in range(max_retries):
            try:
                resp = embed_client.embeddings.create(model=model_name, input=batch)
                embs = [np.array(d.embedding, dtype="float32") for d in resp.data]
                # 写缓存并回填
                if cache:
                    for j, e in enumerate(embs):
                        cache.put(batch[j], e.astype("float32").tolist())
                for orig_i, qpos in idx_map.items():
                    if st <= qpos < st + len(batch):
                        vecs[orig_i] = embs[qpos - st]
                time.sleep(0.25)  # 轻微 QPS 限速
                break
            except Exception as e:
                last_err = e
                # 429 / 5xx 等：指数退避+抖动
                msg = str(e).lower()
                if any(k in msg for k in ("429", "rate limit", "temporarily", "timeout", "service unavailable")):
                    time.sleep(delay * (1.3 + random.random()))
                    delay = min(delay * 2, 10.0)
                    continue
                # 其他错误直接抛出
                raise
        else:
            # 某个批次重试耗尽
            raise last_err

    # 兜底：若仍有 None（极少见），填 0 向量
    max_dim = max((len(v) for v in vecs if v is not None), default=768)
    for i in range(len(vecs)):
        if vecs[i] is None:
            vecs[i] = np.zeros((max_dim,), dtype="float32")
    return np.stack(vecs, axis=0)

# ===================== Few-shot 语义检索（全部从 config 取参） =====================
class FewShotRetriever:
    """
    用法：
        r = FewShotRetriever(project_config)
        r.build(samples)  # samples: list[{question, sql, ...}]
        shots = r.top_k(question, k=project_config.few_shot_k)  # 每条含 _score
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.samples: List[Dict[str, Any]] = []
        self.sample_vec: Optional[np.ndarray] = None
        self._tok_samples: List[List[str]] = []
        self._idf: Dict[str, float] = {}
        # —— 由 config 提供 —— #
        self._embed_model = cfg.embedding_model
        self._embed_bs = cfg.embedding_batch_size
        self._cache = _EmbedCache(cfg.embedding_cache_path, cfg.embedding_model)

    def build(self, samples: List[Dict[str, Any]]):
        self.samples = [s for s in samples if "question" in s and "sql" in s]
        # 语义向量（失败自动回退到 IDF）
        try:
            texts = [str(s["question"]) for s in self.samples]
            mat = _embed_texts(
                texts=texts,
                model_name=self._embed_model,
                batch_size=self._embed_bs,
                cache=self._cache
            )
            self.sample_vec = _l2_normalize(mat.astype("float32"))
        except Exception as e:
            print("语义向量构建失败，回退到 IDF：", e)
            self.sample_vec = None
        # IDF 索引
        self._tok_samples = [_tokenize(s["question"]) for s in self.samples]
        self._idf = _idf(self._tok_samples)

    def _idf_scores(self, q: str) -> np.ndarray:
        qtok = _tokenize(q)
        scores = [_sim_idf_overlap(qtok, toks, self._idf) for toks in self._tok_samples]
        mx = max(scores) if scores else 1.0
        return np.array([(s / mx if mx > 0 else 0.0) for s in scores], dtype="float32")

    def _semantic_scores(self, q: str) -> Optional[np.ndarray]:
        if self.sample_vec is None:
            return None
        try:
            qv = _embed_texts(
                texts=[q],
                model_name=self._embed_model,
                batch_size=1,
                cache=self._cache
            )[0]
            qv = qv / (np.linalg.norm(qv) + 1e-12)
            cos = self.sample_vec @ qv  # [-1,1]
            return (cos + 1.0) / 2.0
        except Exception as e:
            print("查询向量失败，回退到 IDF：", e)
            return None

    def top_k(self, question: str, k: int) -> List[Dict[str, Any]]:
        if not self.samples or k <= 0:
            return []
        idf_s = self._idf_scores(question)
        sem_s = self._semantic_scores(question)
        if sem_s is None or not self.cfg.use_hybrid_retrieval:
            fused = idf_s
        else:
            a = float(self.cfg.retrieval_hybrid_alpha)
            fused = a * sem_s + (1.0 - a) * idf_s
        order = np.argsort(-fused)[:k]
        out = []
        for idx in order:
            item = dict(self.samples[idx])
            item["_score"] = float(fused[idx])
            out.append(item)
        return out

def few_shot_block(examples: List[Dict[str, Any]]) -> str:
    if not examples:
        return ""
    lines = []
    for i, ex in enumerate(examples, 1):
        q = str(ex["question"]).strip().replace("\n", " ")
        sql = process_sql_answer(ex["sql"])
        sc = ex.get("_score", 0.0)
        lines.append(f"【示例{i} | score={sc:.3f}】\n问题: {q}\nSQL: {sql}\n")
    return "\n".join(lines)

# ===================== Schema & 先验 =====================
def extract_sqlite_schema(db_path: str) -> Dict[str, Dict[str, Any]]:
    meta: Dict[str, Dict[str, Any]] = {}
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    tables = [r[0] for r in cur.fetchall()]
    for t in tables:
        cur.execute(f"PRAGMA table_info('{t}')")
        cols = [(r[1], r[2], r[3], r[4], r[5]) for r in cur.fetchall()]
        cur.execute(f"PRAGMA foreign_key_list('{t}')")
        fks = [(r[3], r[2], r[4]) for r in cur.fetchall()]  # from_col, to_table, to_col
        meta[t] = {"columns": cols, "fks": fks}
    conn.close()
    return meta

def read_alias_from_excel(excel_path: str) -> Dict[str, List[str]]:
    alias: Dict[str, List[str]] = {}
    try:
        df = pd.read_excel(excel_path)
    except Exception:
        return alias
    cols = [c.lower() for c in df.columns]
    it = next((i for i,c in enumerate(cols) if c in ("table","表","表名","table_name")), None)
    ic = next((i for i,c in enumerate(cols) if c in ("column","字段","字段名","列","col","column_name")), None)
    ia = next((i for i,c in enumerate(cols) if c in ("别名","业务别名","描述","说明","comment","remark")), None)
    if it is None or ic is None:
        return alias
    for _, row in df.iterrows():
        t = str(row[df.columns[it]]).strip()
        c = str(row[df.columns[ic]]).strip()
        if not t or not c:
            continue
        key = f"{t}.{c}"
        vals: List[str] = []
        if ia is not None:
            raw = str(row[df.columns[ia]]).strip()
            if raw and raw.lower() not in ("nan","none"):
                vals = [w for w in _tokenize(raw) if w]
        alias[key] = list(set(vals))
    return alias

def _table_score(question_tokens: List[str], table: str, cols: List[Tuple], alias: Dict[str, List[str]]) -> float:
    names = [table] + [c[0] for c in cols]
    words = set()
    for n in names:
        words |= set(_tokenize(n))
    for c in cols:
        words |= set(alias.get(f"{table}.{c[0]}", []))
    inter = set(question_tokens) & words
    return len(inter) / math.log(len(cols) + 2)

def select_relevant_schema(question: str,
                           schema_meta: Dict[str, Any],
                           alias: Dict[str, List[str]],
                           top_n: int) -> Dict[str, Any]:
    q_toks = _tokenize(question)
    scored = []
    for t, info in schema_meta.items():
        s = _table_score(q_toks, t, info["columns"], alias)
        scored.append((s, t))
    scored.sort(key=lambda x: x[0], reverse=True)
    return {t: schema_meta[t] for _, t in scored[:max(1, top_n)]}

def compact_schema_text(schema_sel: Dict[str, Any]) -> str:
    lines = []
    for t, info in schema_sel.items():
        cols = ", ".join([f"{c[0]} {c[1]}" if c[1] else c[0] for c in info["columns"]])
        lines.append(f"TABLE {t}({cols})")
    return "\n".join(lines)

def prior_info_text(schema_sel: Dict[str, Any], alias: Dict[str, List[str]], alias_top: int) -> str:
    fk_lines = []
    for t, info in schema_sel.items():
        for (from_col, to_table, to_col) in info["fks"]:
            fk_lines.append(f"{t}.{from_col} -> {to_table}.{to_col}")
    alias_lines = []
    for t, info in schema_sel.items():
        for (col, *_rest) in info["columns"]:
            k = f"{t}.{col}"
            if alias.get(k):
                alias_lines.append(f"{k} ≈ {', '.join(sorted(set(alias[k])))}")
    if alias_top and len(alias_lines) > alias_top:
        alias_lines = alias_lines[:alias_top] + [f"...（其余 {len(alias_lines)-alias_top} 条省略）"]
    txt = ""
    if fk_lines:
        txt += "外键关系：\n" + "\n".join(fk_lines) + "\n"
    if alias_lines:
        txt += "业务别名/字段含义提示：\n" + "\n".join(alias_lines) + "\n"
    return txt.strip()

# ===================== Prompt & 本地执行/探测/自纠错 =====================
def build_prompt_v2(schema_text: str, prior_text: str, fewshot: str, question: str) -> str:
    rules = (
        "【生成规则】\n"
        "1) 仅输出一条完整的 SQLite 查询语句（以分号结尾），不得输出解释或多余文本；\n"
        "2) 列名/表名必须来自给定 schema；需要连接时请使用外键提示；\n"
        "3) 若题意含聚合/去重/排序/过滤，请在 SQL 中显式体现；\n"
        "4) 若题意不要求修改数据，禁止使用写操作（INSERT/UPDATE/DELETE）；\n"
        "5) 仅允许一条 SELECT 语句；\n"
        "6) 浮点数值至少保留两位小数。率值要求以百分号为单位，即比值是0.9876的时候，需要改为98.76 "
    )
    blocks = [
        "你是一个严格的 Text-to-SQL 助手。根据给定的数据库结构与示例，生成可在 SQLite 直接执行的 SQL。",
        rules,
        f"【数据库结构（子集）】\n{schema_text}",
    ]
    if prior_text:
        blocks.append(f"【先验信息】\n{prior_text}")
    if fewshot:
        blocks.append(f"【参考示例】\n{fewshot}")
    blocks.append(f"【问题】\n{question}\n【输出】\n仅给出 SQL：")
    return "\n\n".join(blocks)

def _attach_limit(sql: str, limit_n: int) -> str:
    s = sql.strip().rstrip(";")
    if re.match(r"^\s*select\b", s, flags=re.I):
        if re.search(r"\blimit\b", s, flags=re.I) is None:
            s += f" LIMIT {limit_n}"
        s += ";"
        return s
    return sql if sql.endswith(";") else sql + ";"

def try_execute_sql_debug(db_path: str, sql: str, limit_n: int) -> Tuple[bool, str, str]:
    """返回 (是否成功, 结果形状/错误文本, trial_sql)。"""
    trial = _attach_limit(sql, limit_n)
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute(trial)
        rows = cur.fetchall()
        col_names = [d[0] for d in cur.description] if cur.description else []
        conn.close()
        shape = f"rows={len(rows)}, cols={len(col_names)}"
        return True, shape, trial
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)}", trial

def try_execute_sql_probe(db_path: str, sql: str, limit_n: int) -> Tuple[bool, str, str, List[Tuple[Any,...]], List[str]]:
    """
    返回：
      ok: bool
      info: 若 ok 则 'rows=X, cols=Y'，否则错误文本
      trial_sql: 实际执行 SQL（自动附加 LIMIT）
      rows: 取回的前 limit_n 行（tuple）
      col_names: 列名列表
    """
    trial = _attach_limit(sql, limit_n)
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute(trial)
        rows = cur.fetchall()
        col_names = [d[0] for d in cur.description] if cur.description else []
        conn.close()
        shape = f"rows={len(rows)}, cols={len(col_names)}"
        return True, shape, trial, rows, col_names
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)}", trial, [], []

def inspect_empty_or_all_null(rows: List[Tuple[Any,...]]) -> Tuple[bool, str]:
    """
    判断结果是否“空”或“全为 NULL”：
      - 空：len(rows) == 0
      - 全 NULL：有行但每行所有值均为 None
    返回 (need_fix:bool, reason:str in {"EMPTY","ALL_NULL",""})
    """
    if len(rows) == 0:
        return True, "EMPTY"
    all_null = True
    for r in rows:
        if any(v is not None for v in r):
            all_null = False
            break
    if all_null:
        return True, "ALL_NULL"
    return False, ""

def build_refine_prompt(previous_sql: str,
                        error_or_shape: str,
                        question: str,
                        schema_text: str,
                        prior_text: str) -> str:
    head = "上一次生成的 SQL 未通过本地执行，请根据错误/结果形状修复。"
    info = f"【问题】\n{question}\n\n【数据库结构（子集）】\n{schema_text}"
    if prior_text:
        info += f"\n\n【先验信息】\n{prior_text}"
    tail = (
        "\n\n【上一次 SQL】\n"
        f"{previous_sql}\n\n"
        f"【错误或结果形状】\n{error_or_shape}\n\n"
        "【修复要求】\n"
        "A) 仅返回一条完整的 SQLite 查询（以分号结尾）；\n"
        "B) 如果是列名/表名错误，请改为 schema 中存在的名称；\n"
        "C) 若结果为空/全为 NULL，请检查连接条件/过滤范围/聚合表达式（适当放宽筛选、添加 IFNULL/COALESCE 避免除零）；\n"
        "D) 如果是语法或聚合/分组问题，请修正语法并保证可执行；\n"
        "E) 保持与问题一致的语义。"
    )
    return "\n".join([head, info, tail])
