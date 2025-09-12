import os

def _find_project_root() -> str:
    here = os.path.abspath(os.path.dirname(__file__))
    candidates = [here, os.path.abspath(os.path.join(here, "..")), os.path.abspath(os.path.join(here, "..", ".."))]
    for root in candidates:
        data_dir = os.path.join(root, "data")
        if os.path.isdir(data_dir):
            if any(os.path.exists(os.path.join(data_dir, f)) for f in ("data.db", "questions.jsonl", "samples.jsonl")):
                return root
    return candidates[1]

class Config:
    # —— 模型 —— #
    llm_model = "qwen3-235b-a22b"
    # 官方提供的文本向量模型（名称以赛方公告为准，可能是 "qwen3-embedder" 或类似）
    embedding_model = "Qwen/Qwen3-Embedding-8B"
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
    embedding_cache_path = os.path.join(result_path, "embed_cache.jsonl")  # 语义向量缓存

    # —— few-shot 语义检索控制 —— #
    few_shot_k = 10
    use_hybrid_retrieval = True     # 语义 + IDF 融合
    retrieval_hybrid_alpha = 0.8    # 融合权重：alpha*semantic + (1-alpha)*idf
    embedding_batch_size = 64

    # —— 生成/纠错控制 —— #
    max_schema_tables = 16
    refinement_rounds = 5
    limit_rows_for_check = 3
    temperature = 0.5
    top_p = 0.7

    # —— 日志 —— #
    verbose = True
    prompt_preview_chars = 1200
    show_alias_top = 30

project_config = Config()
