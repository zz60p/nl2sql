# -*- coding: utf-8 -*-
import os, sys, json, warnings
import pandas as pd
from typing import List

# -------- 导入兜底：从根目录或 src 执行都能找到模块 --------
_CUR = os.path.abspath(os.path.dirname(__file__))
_PARENT = os.path.abspath(os.path.join(_CUR, ".."))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
if _CUR not in sys.path:
    sys.path.insert(0, _CUR)
# -------------------------------------------------------------

from config import project_config
from model.ai_loader import client
from utils import (
    build_prompt_v2, process_sql_answer, few_shot_block,
    extract_sqlite_schema, read_alias_from_excel, select_relevant_schema,
    compact_schema_text, prior_info_text, try_execute_sql_probe, build_refine_prompt,
    FewShotRetriever, inspect_empty_or_all_null
)

warnings.filterwarnings("ignore")

# ========= 带缓存与退避的 LLM 调用 =========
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
        h = __import__("hashlib").sha256(prompt.encode("utf-8")).hexdigest()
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
                __import__("time").sleep(qps_delay)
            return self.cache[key]

        delay = initial_delay
        last_err = None
        import time, random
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

# ========= SQL 生成（含空/NULL 触发的自纠错） =========
def generate_sql_with_refine(question: str,
                             schema_text: str,
                             prior_text: str,
                             fewshot_text: str) -> str:
    # 首轮
    prompt = build_prompt_v2(schema_text, prior_text, fewshot_text, question)
    raw = _llm(prompt, project_config.temperature, project_config.top_p)
    sql = process_sql_answer(raw)

    ok, info, _, rows, _ = try_execute_sql_probe(project_config.db_sqlite_url, sql, project_config.limit_rows_for_check)
    if ok:
        need_fix, reason = inspect_empty_or_all_null(rows)
        if not need_fix:
            return sql
        # 执行成功但结果空/全 NULL，也进入修复
        msg = "执行成功但结果为空" if reason == "EMPTY" else "执行成功但结果全为 NULL"
        prev, err = sql, msg + f"（{info}）"
    else:
        prev, err = sql, info

    # 迭代修复
    for _ in range(getattr(project_config, "refinement_rounds", 2)):
        refine_prompt = build_refine_prompt(prev, err, question, schema_text, prior_text)
        raw2 = _llm(refine_prompt, project_config.temperature, project_config.top_p)
        sql2 = process_sql_answer(raw2)
        ok2, info2, _, rows2, _ = try_execute_sql_probe(project_config.db_sqlite_url, sql2, project_config.limit_rows_for_check)
        if ok2:
            need_fix2, reason2 = inspect_empty_or_all_null(rows2)
            if not need_fix2:
                return sql2
            prev, err = sql2, ( "执行成功但结果为空" if reason2 == "EMPTY" else "执行成功但结果全为 NULL") + f"（{info2}）"
        else:
            prev, err = sql2, info2

    return prev  # 兜底返回最后一次

# ========= 主流程 =========
def process_data_questions():
    os.makedirs(os.path.dirname(project_config.data_answer_path), exist_ok=True)

    # 样例加载与语义检索器
    samples = []
    with open(project_config.samples_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    samples.append(json.loads(line))
                except Exception:
                    pass
    retriever = FewShotRetriever(project_config)
    retriever.build(samples)

    # schema/先验
    schema_meta = extract_sqlite_schema(project_config.db_sqlite_url)
    alias_map   = read_alias_from_excel(project_config.schema_excel_path)

    # 题目
    data = pd.read_json(project_config.questions_path, lines=True, encoding="utf-8")

    out_sqls: List[str] = []
    for _, row in data.iterrows():
        q = str(row["question"])

        # few-shot（语义/混合）
        shots = retriever.top_k(q, k=getattr(project_config, "few_shot_k", 4))
        shot_text = few_shot_block(shots)

        # schema linking + 先验
        schema_sel  = select_relevant_schema(q, schema_meta, alias_map,
                                             top_n=getattr(project_config, "max_schema_tables", 6))
        schema_text = compact_schema_text(schema_sel)
        prior_text  = prior_info_text(schema_sel, alias_map, alias_top=getattr(project_config,"show_alias_top",30))

        # 生成 + 自纠错（含空/NULL 检测）
        sql = generate_sql_with_refine(q, schema_text, prior_text, shot_text)
        out_sqls.append(sql)

        # 控制台最简输出
        print(f"问题：{q}")
        print(f"SQL：{sql}")

    # 写 results.jsonl
    data["sql"] = out_sqls
    output = data[["id","sql"]]
    with open(project_config.data_answer_path, "w", encoding="utf-8") as f:
        for _, row in output.iterrows():
            f.write(json.dumps({"id": row["id"], "sql": row["sql"]}, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    process_data_questions()
