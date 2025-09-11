import os

def _find_project_root() -> str:
    here = os.path.abspath(os.path.dirname(__file__))
    candidates = [
        here,
        os.path.abspath(os.path.join(here, "..")),
        os.path.abspath(os.path.join(here, "..", "..")),
    ]
    for root in candidates:
        data_dir = os.path.join(root, "data")
        if os.path.isdir(data_dir):
            if any(os.path.exists(os.path.join(data_dir, f)) for f in ("data.db", "questions.jsonl", "samples.jsonl")):
                return root
    return candidates[1]

class Config:
    # —— 模型设置 —— #
    llm_model = "qwen3-8b"
    embedding_model = ""
    reranker_model = ""

    # —— 路径 —— #
    base_path = _find_project_root()
    result_path = os.path.join(base_path, "result")
    data_path = os.path.join(base_path, "data")
    db_sqlite_url = os.path.join(data_path, "data.db")
    questions_path = os.path.join(data_path, "questions.jsonl").replace("\\", "/")
    data_answer_path = os.path.join(result_path, "results.jsonl").replace("\\", "/")
    samples_path = os.path.join(data_path, "samples.jsonl").replace("\\", "/")
    schema_excel_path = os.path.join(data_path, "表结构.xlsx").replace("\\", "/")
    debug_log_path = os.path.join(result_path, "debug_log.txt")

    # —— 推理与自纠错控制 —— #
    few_shot_k = 4
    max_schema_tables = 6
    refinement_rounds = 2
    limit_rows_for_check = 3
    temperature = 0.3
    top_p = 0.7

    # —— 可视化日志 —— #
    verbose = True                 # 打印每个步骤
    prompt_preview_chars = 1200    # 提示/修复提示预览最大字符数
    show_alias_top = 30            # 先验信息里别名提示最多显示多少行

project_config = Config()
