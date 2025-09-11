import os
import sys
import json
import warnings
import pandas as pd
from typing import List

# -------- 导入兜底：确保从根目录或 src 目录运行都能找到模块 --------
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
    build_prompt_v2, process_sql_answer, load_samples, pick_few_shots, few_shot_block,
    extract_sqlite_schema, read_alias_from_excel, select_relevant_schema,
    compact_schema_text, prior_info_text, try_execute_sql_debug, build_refine_prompt
)

warnings.filterwarnings("ignore")

# --- 简易 logger：同时打印到控制台和 result/debug_log.txt ---
class Logger:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")
    def log(self, s: str = ""):
        print(s)
        self.f.write(s + "\n")
        self.f.flush()
    def close(self):
        try:
            self.f.close()
        except Exception:
            pass

LOG = Logger(project_config.debug_log_path)

def _preview(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + f"\n...（后续 {len(text)-n} 字省略）"

def _llm_completion(prompt: str) -> str:
    resp = client.chat.completions.create(
        model=project_config.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=project_config.temperature,
        top_p=project_config.top_p,
        extra_body={"enable_thinking": False}
    )
    return resp.choices[0].message.content

def generate_sql_with_refine(question: str,
                             schema_text: str,
                             prior_text: str,
                             fewshot_text: str) -> str:
    """首轮生成 + 本地执行校验 + 最多 N 轮基于错误/形状的自纠错（含详细日志）。"""

    # ---- Step 3: 构造提示并预览 ----
    prompt = build_prompt_v2(schema_text, prior_text, fewshot_text, question)
    if project_config.verbose:
        LOG.log("【Step 3 | Prompt 预览】")
        LOG.log(_preview(prompt, project_config.prompt_preview_chars))

    # ---- Step 4: 首轮生成 ----
    raw = _llm_completion(prompt)
    if project_config.verbose:
        LOG.log("【Step 4 | 模型原始输出】")
        LOG.log(_preview(raw, 1200))
    sql = process_sql_answer(raw)
    if project_config.verbose:
        LOG.log("【Step 4 | 清洗后的 SQL】")
        LOG.log(sql)

    # ---- Step 5: 本地执行试跑 ----
    ok, info, trial_sql = try_execute_sql_debug(project_config.db_sqlite_url, sql, project_config.limit_rows_for_check)
    if project_config.verbose:
        LOG.log("【Step 5 | 试跑 SQL（自动附加 LIMIT）】")
        LOG.log(trial_sql)
        LOG.log(f"【Step 5 | 试跑结果】{ 'OK ' + info if ok else 'ERROR ' + info }")

    if ok:
        return sql

    # ---- Step 6: 迭代修复 ----
    prev = sql
    err = info
    for r in range(project_config.refinement_rounds):
        refine_prompt = build_refine_prompt(prev, err, question, schema_text, prior_text)
        if project_config.verbose:
            LOG.log(f"【Step 6-Round{r+1} | 修复提示 预览】")
            LOG.log(_preview(refine_prompt, project_config.prompt_preview_chars))

        raw2 = _llm_completion(refine_prompt)
        if project_config.verbose:
            LOG.log(f"【Step 6-Round{r+1} | 模型原始输出】")
            LOG.log(_preview(raw2, 1200))

        sql2 = process_sql_answer(raw2)
        if project_config.verbose:
            LOG.log(f"【Step 6-Round{r+1} | 清洗后的 SQL】")
            LOG.log(sql2)

        ok2, info2, trial2 = try_execute_sql_debug(project_config.db_sqlite_url, sql2, project_config.limit_rows_for_check)
        if project_config.verbose:
            LOG.log(f"【Step 6-Round{r+1} | 试跑 SQL】")
            LOG.log(trial2)
            LOG.log(f"【Step 6-Round{r+1} | 试跑结果】{ 'OK ' + info2 if ok2 else 'ERROR ' + info2 }")

        if ok2:
            return sql2
        prev, err = sql2, info2

    # 兜底返回最后一次
    return prev

def process_data_questions():
    # 路径提示
    if project_config.verbose:
        LOG.log("========== 运行环境 ==========")
        LOG.log(f"[Path] base_path     = {os.path.abspath(project_config.base_path)}")
        LOG.log(f"[Path] data_path     = {os.path.abspath(project_config.data_path)}")
        LOG.log(f"[Path] db_sqlite_url = {os.path.abspath(project_config.db_sqlite_url)}")
        LOG.log("=============================\n")

    if not os.path.exists(project_config.db_sqlite_url):
        raise FileNotFoundError(
            "未找到 data.db：\n"
            f"  期望路径: {os.path.abspath(project_config.db_sqlite_url)}\n"
            "请确认 data/ 目录在【项目根目录】下。"
        )

    os.makedirs(os.path.dirname(project_config.data_answer_path), exist_ok=True)

    # ---- Step 0: 读取 few-shot 样例与 schema/先验 ----
    samples = load_samples(project_config.samples_path)
    schema_meta = extract_sqlite_schema(project_config.db_sqlite_url)
    alias_map = read_alias_from_excel(project_config.schema_excel_path)

    data = pd.read_json(project_config.questions_path, lines=True, encoding="utf-8")

    out_sqls: List[str] = []
    for idx, row in data.iterrows():
        qid = row.get("id", idx)
        q = str(row["question"])

        LOG.log("\n============================================================")
        LOG.log(f"【Question #{qid}】{q}")
        LOG.log("============================================================")

        # ---- Step 1: few-shot ----
        shots = pick_few_shots(q, samples, k=project_config.few_shot_k)
        shot_text = few_shot_block(shots)
        if project_config.verbose:
            LOG.log("【Step 1 | few-shot 检索结果】")
            if shots:
                for i, ex in enumerate(shots, 1):
                    LOG.log(f"- 示例{i} | score={ex.get('_score', 0):.3f} | 问题: {ex['question']}")
            else:
                LOG.log("- （无可用示例）")
            LOG.log("【Step 1 | few-shot 文本块（注入到提示）】")
            LOG.log(_preview(shot_text if shot_text else "（空）", 1000))

        # ---- Step 2: schema linking（选子集）+ 先验 ----
        schema_sel = select_relevant_schema(q, schema_meta, alias_map, top_n=project_config.max_schema_tables)
        schema_text = compact_schema_text(schema_sel)
        prior_text = prior_info_text(schema_sel, alias_map, alias_top=project_config.show_alias_top)
        if project_config.verbose:
            LOG.log("【Step 2 | 相关表（按相关度 Top-N）】")
            LOG.log("\n".join([f"- {t}" for t in schema_sel.keys()]))
            LOG.log("【Step 2 | schema 文本块（注入到提示）】")
            LOG.log(schema_text)
            LOG.log("【Step 2 | 先验信息（外键/业务别名）】")
            LOG.log(_preview(prior_text if prior_text else "（无外键/别名可用）", 1200))

        # ---- Step 3~6: 生成 + 自纠错 ----
        sql = generate_sql_with_refine(q, schema_text, prior_text, shot_text)
        out_sqls.append(sql)

        # —— 控制台按“问题/SQL”格式输出（最终 SQL） —— #
        LOG.log("【FINAL 输出】")
        LOG.log(f"问题：{q}")
        LOG.log(f"SQL：{sql}")

    data["sql"] = out_sqls
    output = data[["id", "sql"]]

    # 写出 JSONL（评测使用）
    with open(project_config.data_answer_path, "w", encoding="utf-8") as f:
        for _, row in output.iterrows():
            record = {"id": row["id"], "sql": row["sql"]}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    LOG.log("\n已写出：{}".format(os.path.abspath(project_config.data_answer_path)))
    LOG.log("完整调试日志：{}".format(os.path.abspath(project_config.debug_log_path)))
    LOG.close()

if __name__ == "__main__":
    process_data_questions()
