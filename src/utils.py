import re, json, math, sqlite3
from typing import List, Dict, Tuple, Any
import pandas as pd
from langchain.prompts import ChatPromptTemplate

# ====== 兼容旧接口（保留） ======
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
    answer = answer.strip()
    # 去掉 Markdown 围栏
    answer = answer.replace("```sql", "").replace("```", "").strip("`").strip()
    # 抽取 SELECT ... ;
    m = re.search(r"(SELECT\b.*?;)", answer, flags=re.S | re.I)
    if m:
        answer = m.group(1)
    # 兜底分号
    if not answer.endswith(";"):
        answer += ";"
    return answer

# ====== 文本处理 & few-shot 检索（带打分，便于日志显示） ======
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

def load_samples(samples_path: str) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    try:
        with open(samples_path, "r", encoding="utf-8") as f:
            for line in f:
                j = json.loads(line)
                if "question" in j and "sql" in j:
                    samples.append(j)
    except Exception:
        pass
    return samples

def pick_few_shots(question: str, samples: List[Dict[str, Any]], k: int = 4) -> List[Dict[str, Any]]:
    """返回前 k 条样例，并在每条样例里附加 '_score' 字段用于日志展示。"""
    if not samples or k <= 0:
        return []
    q_toks = _tokenize(question)
    corpus_tokens = [_tokenize(s["question"]) for s in samples]
    idf = _idf(corpus_tokens)
    scored = []
    for i, s in enumerate(samples):
        score = _sim_idf_overlap(q_toks, corpus_tokens[i], idf)
        s2 = dict(s)
        s2["_score"] = float(score)
        scored.append((score, s2))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored[:k]]

def few_shot_block(examples: List[Dict[str, Any]]) -> str:
    if not examples:
        return ""
    lines = []
    for i, ex in enumerate(examples, 1):
        q = str(ex["question"]).strip().replace("\n", " ")
        sql = process_sql_answer(ex["sql"])
        lines.append(f"【示例{i} | score={ex.get('_score', 0):.3f}】\n问题: {q}\nSQL: {sql}\n")
    return "\n".join(lines)

# ====== schema & 先验信息抽取 ======
def extract_sqlite_schema(db_path: str) -> Dict[str, Dict[str, Any]]:
    """
    返回：
    {
      table: {
        "columns": [(name, type, notnull, dflt, pk), ...],
        "fks": [(from_col, to_table, to_col), ...]
      }, ...
    }
    """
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
    """
    读取《表结构.xlsx》以获取业务别名/字段含义。
    返回 { "table.column": ["别名1","别名2",...], ... }
    """
    alias: Dict[str, List[str]] = {}
    try:
        df = pd.read_excel(excel_path)
    except Exception:
        return alias

    cols = [c.lower() for c in df.columns]
    cand_table = [i for i, c in enumerate(cols) if c in ("table", "表", "表名", "table_name")]
    cand_col = [i for i, c in enumerate(cols) if c in ("column", "字段", "字段名", "列", "col", "column_name")]
    cand_alias = [i for i, c in enumerate(cols) if c in ("别名", "业务别名", "描述", "说明", "comment", "remark")]

    if not cand_table or not cand_col:
        return alias
    i_t, i_c = cand_table[0], cand_col[0]
    i_a = cand_alias[0] if cand_alias else None

    for _, row in df.iterrows():
        t = str(row[df.columns[i_t]]).strip()
        c = str(row[df.columns[i_c]]).strip()
        if not t or not c:
            continue
        key = f"{t}.{c}"
        vals: List[str] = []
        if i_a is not None:
            raw = str(row[df.columns[i_a]]).strip()
            if raw and raw.lower() not in ("nan", "none"):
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
    chosen = {t: schema_meta[t] for _, t in scored[:max(1, top_n)]}
    return chosen

def compact_schema_text(schema_sel: Dict[str, Any]) -> str:
    lines = []
    for t, info in schema_sel.items():
        cols = ", ".join([f"{c[0]} {c[1]}" if c[1] else c[0] for c in info["columns"]])
        lines.append(f"TABLE {t}({cols})")
    return "\n".join(lines)

def prior_info_text(schema_sel: Dict[str, Any], alias: Dict[str, List[str]], alias_top: int = 30) -> str:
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

# ====== 提示模板 V2（含先验、few-shot、规则） ======
def build_prompt_v2(schema_text: str, prior_text: str, fewshot: str, question: str) -> str:
    rules = (
        "【生成规则】\n"
        "1) 仅输出一条完整的 SQLite 查询语句（以分号结尾），不得输出解释或多余文本；\n"
        "2) 列名/表名必须来自给定 schema；需要连接时请使用外键提示；\n"
        "3) 若题意含聚合/去重/排序/过滤，请在 SQL 中显式体现；\n"
        "4) 若题意不要求修改数据，禁止使用写操作（INSERT/UPDATE/DELETE）；\n"
        "5) 仅允许一条 SELECT 语句；"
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

# ====== SQLite 执行与自纠错（新增 debug 版本，返回试跑 SQL） ======
def _attach_limit(sql: str, limit_n: int) -> str:
    s = sql.strip().rstrip(";")
    if re.match(r"^\s*select\b", s, flags=re.I):
        if re.search(r"\blimit\b", s, flags=re.I) is None:
            s += f" LIMIT {limit_n}"
        s += ";"
        return s
    return sql if sql.endswith(";") else sql + ";"

def try_execute_sql(db_path: str, sql: str, limit_n: int = 3) -> Tuple[bool, str]:
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        trial = _attach_limit(sql, limit_n)
        cur.execute(trial)
        rows = cur.fetchall()
        col_names = [d[0] for d in cur.description] if cur.description else []
        conn.close()
        shape = f"rows={len(rows)}, cols={len(col_names)}"
        return True, shape
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)}"

def try_execute_sql_debug(db_path: str, sql: str, limit_n: int = 3) -> Tuple[bool, str, str]:
    """与 try_execute_sql 相同，但额外返回 trial_sql（加了 LIMIT 的 SQL），便于日志显示。"""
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

def build_refine_prompt(previous_sql: str,
                        error_or_shape: str,
                        question: str,
                        schema_text: str,
                        prior_text: str) -> str:
    """
    生成“基于错误/结果形状”的修复提示，用于自纠错轮次。
    previous_sql : 上一轮生成的 SQL（已清洗）
    error_or_shape : 上次试跑的错误信息，或 OK 时的结果形状描述（rows/cols）
    question : 原问题
    schema_text : 本题注入提示的 schema 子集文本
    prior_text : 先验信息（外键/业务别名等），可为空
    """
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
        "C) 如果是语法错误或聚合/分组问题，请修正语法并保证可执行；\n"
        "D) 保持与问题一致的语义。"
    )
    return "\n".join([head, info, tail])
