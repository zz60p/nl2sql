# NL2SQL-Baseline (Enhanced) — README

一个基于 **通用 LLM API** 的 Text-to-SQL 方案：支持 **few-shot**、**schema linking**、**先验信息注入（外键/业务别名）**、以及 **执行时增强的自纠错**（SQLite 试跑 + 错误/结果形状回灌）。适配本次竞赛的数据与评测格式（`{id, sql}` 的 JSONL）。

---

## 目录

* [功能特性](#功能特性)
* [项目结构](#项目结构)
* [依赖安装](#依赖安装)
* [数据准备](#数据准备)
* [配置说明](#配置说明)
* [运行方法](#运行方法)
* [输出与日志](#输出与日志)
* [数据文件格式](#数据文件格式)
* [可调超参](#可调超参)
* [常见问题排查](#常见问题排查)
* [示例日志片段](#示例日志片段)
* [许可](#许可)

---

## 功能特性

* **Few-shot 提示优先**：从 `data/samples.jsonl` 检索 K 条相似示例，随题注入提示，优于单纯 zero-shot。
* **多步/多模块分解**：

  1. *Schema Linking*：按题干与别名匹配选出相关表的 **子集 schema**；
  2. *SQL 生成*：基于模板 + few-shot + 先验信息；
  3. *SQL Refinement*：执行失败时，基于错误或结果形状构造修复提示，迭代 1\~N 轮自纠错。
* **先验信息注入**：自动抽取外键关系与字段 **业务别名/释义**（来自《表结构.xlsx》），作为“先验”强化对齐。
* **执行时增强**：在本地 SQLite（`data.db`）进行 *LIMIT 试跑*，将报错或结果形状 `rows/cols` 反馈给模型修复。
* **可视化调试**：控制台与 `result/debug_log.txt` 输出 **逐步日志**（few-shot 选中、schema 与先验、提示预览、试跑 SQL、错误信息等）。

---

## 项目结构

```
nl2sql-baseline/
├─ config.py                 # 全局配置（自动探测项目根）
├─ requirements.txt
├─ src/
│  ├─ data_extraction.py     # 主入口：few-shot → schema linking → 生成 → 自纠错 → 写出
│  └─ utils.py               # 工具函数：清洗、检索、schema/先验、执行校验、修复提示等
├─ model/
│  ├─ __init__.py            # 使其成为包
│  └─ ai_loader.py           # OpenAI 兼容客户端（支持环境变量覆盖 base_url/API key）
├─ data/
│  ├─ data.db                # SQLite 数据库
│  ├─ questions.jsonl        # 题目：{id, question}
│  ├─ samples.jsonl          # few-shot 样例：{question, sql}
│  └─ 表结构.xlsx            # 表/字段/别名/描述（可选但强烈建议）
└─ result/
   ├─ results.jsonl          # 运行生成：{id, sql}
   └─ debug_log.txt          # 详细调试日志（按题记录每个步骤）
```

> **注意**：`config.py` 位于项目根；`src/` 下运行或根目录运行均可，`config.py` 会自动探测 `data/` 路径。

---

## 依赖安装

```bash
pip install -r requirements.txt
```

依赖（固定常用版本）：

* `openai`
* `pandas`
* `langchain`, `langchain-community`
* `openpyxl`（用于读取《表结构.xlsx》）

---

## 数据准备

将以下文件放在 `data/` 目录下：

* `data.db`（SQLite）
* `questions.jsonl`（逐行 `{"id": <int>, "question": "<str>"}`）
* `samples.jsonl`（逐行 `{"question": "<str>", "sql": "<SQLite SQL>"}`）
* `表结构.xlsx`（可选，但影响“先验信息”效果）

---

## 配置说明

### 1) `config.py` 关键项

```python
class Config:
    llm_model = "qwen3-8b"      # 官方允许的模型名
    # embedding_model / reranker_model 可留空或按需填写官方允许模型

    base_path = <自动探测>
    data_path = <base_path>/data
    result_path = <base_path>/result

    # 重要路径
    db_sqlite_url = data/data.db
    questions_path = data/questions.jsonl
    samples_path = data/samples.jsonl
    schema_excel_path = data/表结构.xlsx
    data_answer_path = result/results.jsonl
    debug_log_path = result/debug_log.txt

    # 推理&自纠错
    few_shot_k = 4
    max_schema_tables = 6
    refinement_rounds = 2
    limit_rows_for_check = 3
    temperature = 0.3
    top_p = 0.7

    # 日志
    verbose = True
    prompt_preview_chars = 1200
    show_alias_top = 30
```

### 2) LLM API 设置（环境变量）

`model/ai_loader.py` 支持环境变量覆盖：

* `LLM_BASE_URL`（默认：`http://aigc.gdeia.com:31300/llm/v1`）
* `LLM_API_KEY`（默认：占位，实际请用赛事颁发 Key）

Windows 示例：

```powershell
set LLM_BASE_URL=http://aigc.gdeia.com:31300/llm/v1
set LLM_API_KEY=YOUR_COMPETITION_API_KEY
```

Linux/macOS：

```bash
export LLM_BASE_URL=http://aigc.gdeia.com:31300/llm/v1
export LLM_API_KEY=YOUR_COMPETITION_API_KEY
```

---

## 运行方法

**从项目根目录运行：**

```bash
python src/data_extraction.py
# 或模块方式
python -m src.data_extraction
```

**从 src 目录运行也可**（有路径兜底）：

```bash
cd src
python data_extraction.py
```

---

## 输出与日志

* 评测提交文件：`result/results.jsonl`（逐行形如 `{"id": 1, "sql": "SELECT ..."}`）
* 调试日志：`result/debug_log.txt`

  * 每道题包含：few-shot 选择、schema 子集与先验、提示预览、模型原始输出/清洗后 SQL、试跑 SQL（自动附 `LIMIT`）、错误信息、自纠错轮次等
* 控制台也会同步打印同样的步骤（可在 `config.py` 将 `verbose=False` 仅写文件不打印）

---

## 数据文件格式

### `questions.jsonl`

```json
{"id": 1, "question": "请问2024年1月1日人工话务总量是多少单？"}
{"id": 2, "question": "请问2024年热线咨询市民满意率是百分之多少？"}
```

### `samples.jsonl`

```json
{"question": "2024年1月1日人工话务总量？", "sql": "SELECT COUNT(*) FROM calls WHERE call_date = '2024-01-01' AND call_type = '人工';"}
{"question": "2024年热线咨询市民满意率？", "sql": "SELECT COUNT(CASE WHEN satisfaction='满意' THEN 1 END)*100.0/COUNT(*) AS 满意率 FROM hotline_calls WHERE year=2024;"}
```

> **注意**：`sql` 必须是 **SQLite 可执行** 的单条 `SELECT` 语句（以 `;` 结尾）。

---

## 可调超参

* `few_shot_k`：few-shot 例子数量，通常 2\~6；过多会拉长提示。
* `max_schema_tables`：schema linking 选入的相关表上限；一般 4\~8 之间试验。
* `refinement_rounds`：执行失败后的自纠错轮数，建议 1\~3。
* `limit_rows_for_check`：试跑时自动追加的 `LIMIT` 行数，无需太大（3\~5）。
* `temperature` / `top_p`：控制生成多样性；SQL 任务一般偏保守。

---

## 常见问题排查

1. **`sqlite3.OperationalError: unable to open database file`**

   * 确认 `data/data.db` 存在；
   * 确认从项目根或 `src/` 运行；`config.py` 会自动探测，但若移动了目录结构请相应调整。
2. **`ModuleNotFoundError: No module named 'model'`**

   * 确认 `model/__init__.py` 存在；
   * 确认从根或 `src/` 运行（代码里已添加 `sys.path` 兜底）。
3. **`ImportError: cannot import name 'build_refine_prompt' from 'utils'`**

   * 覆盖 `src/utils.py` 为本仓版本（包含该函数）。
4. **Windows 中文路径/编码问题**

   * 使用 UTF-8 终端（PowerShell/Windows Terminal），或在代码/IDE 中设置 UTF-8。
5. **`openpyxl` 报错**

   * 重新安装：`pip install --upgrade --force-reinstall openpyxl`

---

## 示例日志片段

```
============================================================
【Question #101】请问2024年1月1日人工话务总量是多少单？
============================================================
【Step 1 | few-shot 检索结果】
- 示例1 | score=1.732 | 问题: 2024年1月1日人工话务总量？
- 示例2 | score=1.386 | 问题: 2024年1月人工话务总量？
【Step 1 | few-shot 文本块（注入到提示）】
【示例1 | score=1.732】
问题: 2024年1月1日人工话务总量？
SQL: SELECT COUNT(*) FROM calls WHERE call_date='2024-01-01' AND call_type='人工';

【Step 2 | 相关表（按相关度 Top-N）】
- calls
- hotline_calls
【Step 2 | schema 文本块（注入到提示）】
TABLE calls(id INTEGER, call_date TEXT, call_type TEXT, ...)
【Step 2 | 先验信息（外键/业务别名）】
calls.call_type ≈ 人工, 接通, ...
...

【Step 3 | Prompt 预览】
（提示片段）

【Step 4 | 模型原始输出】
（可能含解释的文本）

【Step 4 | 清洗后的 SQL】
SELECT COUNT(*) FROM calls WHERE call_date='2024-01-01' AND call_type='人工';

【Step 5 | 试跑 SQL（自动附加 LIMIT）】
SELECT COUNT(*) FROM calls WHERE call_date='2024-01-01' AND call_type='人工' LIMIT 3;
【Step 5 | 试跑结果】OK rows=1, cols=1

【FINAL 输出】
问题：请问2024年1月1日人工话务总量是多少单？
SQL：SELECT COUNT(*) FROM calls WHERE call_date='2024-01-01' AND call_type='人工';
```

---

## 许可

本仓用于竞赛与学习目的。使用时请遵守赛事规则与相应 API 的服务条款。
