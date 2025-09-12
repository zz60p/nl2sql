# -*- coding: utf-8 -*-
"""
评测流程（分层抽样 + 可配置随机种子 + 错误日志增强 + 分级准确率）

输入：result/samples_with_result.jsonl（由 run_samples_sql.py 生成）
划分：按 level 分层抽样；默认 seed=None => 每次随机不同；可用 --seed 或环境变量 EVAL_SEED 指定
评测：few-shot（train）+ schema linking + 轻量 refine（含空/NULL 场景）生成 SQL 并执行
逐条打印：
  Question: ...
  Level: ...
  GT: [...]
  PRED: [...]
  MATCH: True/False
  （当 MATCH=False 时，额外打印）
  ORIG_SQL: <样本自带SQL>
  PRED_SQL: <生成SQL>

汇总：
  Accuracy = 命中/总数
  Syntax Correctness = 可执行/总数
  Per-level Accuracy（每个 level 的正确率）

输出文件：
  result/eval_report.txt          # 全量逐条记录 + 指标 + split seed + 分级准确率
  result/eval_mismatches.txt      # 仅未匹配条目的关键信息（含 ORIG_SQL/PRED_SQL）
"""
import os
import sys
import json
import argparse
import hashlib
import sqlite3
import random
import time
from typing import List, Dict, Any, Tuple

# -------- 导入兜底 --------
_CUR = os.path.abspath(os.path.dirname(__file__))
_PARENT = os.path.abspath(os.path.join(_CUR, ".."))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
if _CUR not in sys.path:
    sys.path.insert(0, _CUR)
# -------------------------

from config import project_config
from model.ai_loader import client
from utils import (
    build_prompt_v2, process_sql_answer, few_shot_block,
    extract_sqlite_schema, read_alias_from_excel, select_relevant_schema,
    compact_schema_text, prior_info_text, FewShotRetriever,
    try_execute_sql_probe, inspect_empty_or_all_null, build_refine_prompt
)

# ==================== LLM（缓存+退避） ====================
class _LLMCaller:
    def __init__(self, cache_path: str, model_name: str):
        self.cache_path = cache_path
        self.model_name = model_name
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        self.cache = {}
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        kv = json.loads(line)
                        self.cache[kv["k"]] = kv["v"]
                    except Exception:
                        continue

    def _key(self, prompt: str) -> str:
        h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        return f"{self.model_name}:{h}"

    def call(self, prompt: str,
             temperature: float,
             top_p: float,
             qps_delay: float = 0.8,
             max_retries: int = 8,
             initial_delay: float = 1.0,
             max_delay: float = 30.0) -> str:
        key = self._key(prompt)
        if key in self.cache:
            if qps_delay > 0:
                time.sleep(qps_delay)
            return self.cache[key]

        delay = initial_delay
        last_err = None
        for _ in range(max_retries):
            try:
                resp = client.chat.completions.create(
                    model=project_config.llm_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    top_p=top_p,
                    extra_body={"enable_thinking": False}
                )
                content = resp.choices[0].message.content
                self.cache[key] = content
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"k": key, "v": content}, ensure_ascii=False) + "\n")
                if qps_delay > 0:
                    time.sleep(qps_delay)
                return content
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if any(k in msg for k in ("429","rate limit","temporar","timeout","service")):
                    wait = min(max_delay, delay * (1.5 + random.random()))
                    time.sleep(wait)
                    delay = max(delay * 2, wait)
                    continue
                break
        raise last_err

_llm = _LLMCaller(os.path.join(project_config.result_path, "llm_cache.jsonl"),
                  project_config.llm_model).call

# ==================== DB & 结果比较 ====================
def _open_db(db_path: str) -> sqlite3.Connection:
    assert os.path.exists(db_path), f"未找到数据库文件：{db_path}"
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try: conn.execute("PRAGMA foreign_keys = ON;")
    except Exception: pass
    return conn

def _is_select_like(sql: str) -> bool:
    s = str(sql).lstrip().lower()
    return s.startswith("select") or s.startswith("with")

def _run_sql_rows(conn: sqlite3.Connection, sql: str) -> Tuple[bool, Any]:
    if not isinstance(sql, str):
        return False, {"error": "SQL 不是字符串"}
    s = sql.strip().rstrip(";") + ";"
    if not _is_select_like(s):
        return False, {"error": "只支持执行 SELECT/WITH 查询"}
    try:
        cur = conn.cursor()
        cur.execute(s)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
        result = [{cols[i]: row[i] for i in range(len(cols))} for row in rows]
        return True, result
    except Exception as e:
        return False, {"error": f"{type(e).__name__}: {str(e)}"}

def _normalize_scalar(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    s = str(v).strip()
    if s.replace(".", "", 1).replace("-", "", 1).isdigit():
        try:
            return round(float(s), 6)
        except Exception:
            pass
    return s

def _canon_row_values_from_dictrow(row: Dict[str, Any]) -> Tuple[Any, ...]:
    vals = [_normalize_scalar(v) for v in row.values()]
    return tuple(sorted(vals, key=lambda x: (str(type(x)), x)))

def _canon_multiset(rows: List[Dict[str, Any]]) -> Dict[Tuple[Any, ...], int]:
    counter: Dict[Tuple[Any, ...], int] = {}
    for r in rows:
        key = _canon_row_values_from_dictrow(r)
        counter[key] = counter.get(key, 0) + 1
    return counter

# ==================== 数据加载 & 分层抽样（随机种子） ====================
def _load_samples_with_result(path: str) -> List[Dict[str, Any]]:
    arr = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    arr.append(json.loads(line))
                except Exception:
                    pass
    return arr

def stratified_split_by_level(records: List[Dict[str, Any]],
                              train_ratio: float = 0.7,
                              rng: random.Random = None):
    """
    按 level 分层划分：
      - 每个 level 内做独立洗牌（使用传入的 rng）
      - 前 train_ratio 进入 train，其余进入 test
    若记录缺少 level，归入 'UNKNOWN' 组。
    """
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        lvl = str(r.get("level", "UNKNOWN"))
        buckets.setdefault(lvl, []).append(r)

    if rng is None:
        rng = random.Random()

    train, test = [], []
    for lvl, arr in buckets.items():
        arr_copy = arr[:]
        rng.shuffle(arr_copy)
        k = int(len(arr_copy) * train_ratio)
        train.extend(arr_copy[:k])
        test.extend(arr_copy[k:])
    return train, test

# ==================== 生成 SQL（few-shot + schema linking + 空/NULL refine） ====================
def generate_sql_for_question(question: str,
                              retriever: FewShotRetriever,
                              schema_meta: Dict[str, Any],
                              alias_map: Dict[str, List[str]]) -> str:
    # few-shot（直接用已构建好的 retriever）
    shots = retriever.top_k(question, k=getattr(project_config, "few_shot_k", 4))
    fewshot_text = few_shot_block(shots)

    # schema linking + 先验
    schema_sel  = select_relevant_schema(question, schema_meta, alias_map,
                                         top_n=getattr(project_config, "max_schema_tables", 6))
    schema_text = compact_schema_text(schema_sel)
    prior_text  = prior_info_text(schema_sel, alias_map, alias_top=getattr(project_config, "show_alias_top", 30))

    # 首轮生成
    prompt = build_prompt_v2(schema_text, prior_text, fewshot_text, question)
    raw = _llm(prompt, project_config.temperature, project_config.top_p)
    sql = process_sql_answer(raw)

    # 探测执行：错误 or 空/全 NULL -> refine
    ok, info, _, rows, _ = try_execute_sql_probe(project_config.db_sqlite_url, sql, project_config.limit_rows_for_check)
    if ok:
        need_fix, reason = inspect_empty_or_all_null(rows)
        if not need_fix:
            return sql
        err = "执行成功但结果为空" if reason == "EMPTY" else "执行成功但结果全为 NULL"
        prev = sql
    else:
        prev, err = sql, info

    refine_prompt = build_refine_prompt(prev, err + (f"（{info}）" if ok else ""), question, schema_text, prior_text)
    raw2 = _llm(refine_prompt, project_config.temperature, project_config.top_p)
    sql2 = process_sql_answer(raw2)
    return sql2

# ==================== 主流程 ====================
def _resolve_seed(cli_seed: int | None) -> int | None:
    """
    解析最终 seed：
      优先 CLI --seed，其次环境变量 EVAL_SEED；两者都没有则返回 None（表示每次随机）。
    """
    if cli_seed is not None:
        return int(cli_seed)
    env = os.getenv("EVAL_SEED", "").strip()
    if env:
        try:
            return int(env)
        except Exception:
            pass
    return None  # None => 非固定

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_ratio", type=float, default=0.7, help="训练集比例（按 level 分层后切分）")
    parser.add_argument("--seed", type=int, default=None, help="随机种子；默认不固定（每次不同）")
    args = parser.parse_args()

    os.makedirs(project_config.result_path, exist_ok=True)
    samples_path   = os.path.join(project_config.data_path, "samples_with_result.jsonl")
    report_path    = os.path.join(project_config.result_path, "eval_report.txt")
    mismatch_path  = os.path.join(project_config.result_path, "eval_mismatches.txt")

    if not os.path.exists(samples_path):
        raise FileNotFoundError(f"未找到 {samples_path}，请先运行 run_samples_sql.py 生成")

    # 读取样本
    samples_wr = _load_samples_with_result(samples_path)
    if not samples_wr:
        print("samples_with_result.jsonl 为空")
        return

    # ===== 分层抽样：按 level + 随机洗牌（seed 可控） =====
    seed = _resolve_seed(args.seed)
    rng = random.Random(seed if seed is not None else time.time_ns())
    train_wr, test_wr = stratified_split_by_level(samples_wr, train_ratio=args.train_ratio, rng=rng)
    split_info = f"Split seed: {seed if seed is not None else 'RANDOM'}  (train_ratio={args.train_ratio})"
    print(split_info)

    # 构建 train few-shot 样本（仅保留 question/sql）
    train_samples = []
    for r in train_wr:
        q = r.get("question"); s = r.get("sql")
        if q and s:
            train_samples.append({"question": q, "sql": s})

    # Few-shot 检索器（一次构建，反复查询）
    retriever = FewShotRetriever(project_config)
    retriever.build(train_samples)

    # 预取 schema/先验
    schema_meta = extract_sqlite_schema(project_config.db_sqlite_url)
    alias_map   = read_alias_from_excel(project_config.schema_excel_path)

    # 打开 DB
    conn = _open_db(project_config.db_sqlite_url)

    total, hit = 0, 0
    syntax_ok = 0
    # —— 分级统计 —— #
    level_stats: Dict[str, Dict[str, int]] = {}   # {level: {"total":X, "hit":Y, "syntax_ok":Z}}
    lines_out: List[str] = [split_info, ""]
    mismatches: List[str] = []

    for rec in test_wr:
        rid      = rec.get("id")
        question = rec.get("question")
        level    = str(rec.get("level", "UNKNOWN"))
        gt       = rec.get("result")   # list 或 {"error":...}
        orig_sql = rec.get("sql")      # 样本自带 SQL（产生 GT）

        total += 1
        level_stats.setdefault(level, {"total": 0, "hit": 0, "syntax_ok": 0})
        level_stats[level]["total"] += 1

        # 生成 SQL & 执行
        sql_pred = generate_sql_for_question(question, retriever, schema_meta, alias_map)
        ok, pred = _run_sql_rows(conn, sql_pred)
        if ok:
            syntax_ok += 1
            level_stats[level]["syntax_ok"] += 1

        # 仅当两边都是 list 时比较“数据值多重集合”
        if isinstance(gt, list) and ok and isinstance(pred, list):
            ms_gt   = _canon_multiset(gt)
            ms_pred = _canon_multiset(pred)
            matched = (ms_gt == ms_pred)
        else:
            matched = False

        # —— 每条打印（含 question 与 level） —— #
        print(f"Question: {question}")
        print(f"Level: {level}")
        print(f"GT: {json.dumps(gt, ensure_ascii=False)}")
        print(f"PRED: {json.dumps(pred if isinstance(pred, list) else pred, ensure_ascii=False)}")
        print(f"MATCH: {matched}")
        if not matched:
            print(f"ORIG_SQL: {orig_sql}")
            print(f"PRED_SQL: {sql_pred}")
        print()  # 空行

        # 写入总报告
        lines_out.append(f"Question: {question}")
        lines_out.append(f"Level: {level}")
        lines_out.append(f"GT: {json.dumps(gt, ensure_ascii=False)}")
        lines_out.append(f"PRED: {json.dumps(pred if isinstance(pred, list) else pred, ensure_ascii=False)}")
        lines_out.append(f"MATCH: {matched}")
        if not matched:
            lines_out.append(f"ORIG_SQL: {orig_sql}")
            lines_out.append(f"PRED_SQL: {sql_pred}")
        lines_out.append("")

        # 写入未匹配专用文件
        if not matched:
            mismatches.append(
                "\n".join([
                    f"id: {rid}",
                    f"level: {level}",
                    f"question: {question}",
                    f"ORIG_SQL: {orig_sql}",
                    f"PRED_SQL: {sql_pred}",
                    f"GT: {json.dumps(gt, ensure_ascii=False)}",
                    f"PRED: {json.dumps(pred if isinstance(pred, list) else pred, ensure_ascii=False)}",
                    "-"*60
                ])
            )
        else:
            hit += 1
            level_stats[level]["hit"] += 1

    conn.close()

    # —— 总体指标 —— #
    acc = (hit / total) if total else 0.0
    syn = (syntax_ok / total) if total else 0.0
    summary1 = f"Accuracy = {hit}/{total} = {acc:.4f}"
    summary2 = f"Syntax Correctness = {syntax_ok}/{total} = {syn:.4f}"
    print(summary1)
    print(summary2)

    # —— 各 level 正确率 —— #
    per_level_lines = ["Per-level Accuracy:"]
    for lvl in sorted(level_stats.keys()):
        lt = level_stats[lvl]["total"]
        lh = level_stats[lvl]["hit"]
        acc_l = (lh / lt) if lt else 0.0
        per_level_lines.append(f"  - Level={lvl}: {lh}/{lt} = {acc_l:.4f}")
    per_level_text = "\n".join(per_level_lines)
    print(per_level_text)

    # 写报告
    with open(report_path, "w", encoding="utf-8") as fout:
        fout.write("\n".join(lines_out) + "\n" + summary1 + "\n" + summary2 + "\n" + per_level_text + "\n" + split_info + "\n")

    if mismatches:
        with open(mismatch_path, "w", encoding="utf-8") as fm:
            fm.write("\n".join(mismatches) + "\n" + split_info + "\n")
    else:
        with open(mismatch_path, "w", encoding="utf-8") as fm:
            fm.write("All matched.\n" + split_info + "\n")

if __name__ == "__main__":
    main()
