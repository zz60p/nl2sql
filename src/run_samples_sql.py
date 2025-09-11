# -*- coding: utf-8 -*-
import os
import json
import sqlite3
from typing import List, Dict, Any, Tuple

# ---- 自动定位项目根与数据路径 ----
def find_project_root() -> str:
    here = os.path.abspath(os.path.dirname(__file__))
    candidates = [
        os.path.abspath(os.path.join(here, "..")),      # 常见：src/ 的上级
        here,                                           # 若脚本放在根
        os.path.abspath(os.path.join(here, "..", "..")),# 兜底
    ]
    for root in candidates:
        data_dir = os.path.join(root, "data")
        if os.path.isdir(data_dir) and os.path.exists(os.path.join(data_dir, "samples.jsonl")):
            return root
    return candidates[0]

ROOT = find_project_root()
DATA_DIR = os.path.join(ROOT, "data")
RESULT_DIR = os.path.join(ROOT, "result")
os.makedirs(RESULT_DIR, exist_ok=True)

DB_PATH = os.path.join(DATA_DIR, "data.db")
SAMPLES_PATH = os.path.join(DATA_DIR, "samples.jsonl")
OUT_PATH = os.path.join(DATA_DIR, "samples_with_result.jsonl")

# ---- 工具函数 ----
def open_db(db_path: str) -> sqlite3.Connection:
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"未找到数据库文件：{db_path}")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    # sqlite 默认即可，这里可选启用外键
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
    except Exception:
        pass
    return conn

def is_select_like(sql: str) -> bool:
    s = sql.lstrip().lower()
    return s.startswith("select") or s.startswith("with")

def run_sql(conn: sqlite3.Connection, sql: str) -> Tuple[bool, Any]:
    """
    执行单条 SQL：
    - 仅执行 SELECT/CTE 查询；其他语句直接拒绝（避免写操作）
    - 成功返回 (True, List[Dict])；失败返回 (False, "错误信息")
    """
    if not isinstance(sql, str):
        return False, "SQL 不是字符串"

    sql_clean = sql.strip().rstrip(";") + ";"
    if not is_select_like(sql_clean):
        return False, "只支持执行 SELECT/WITH 查询，已拒绝非查询语句"

    try:
        cur = conn.cursor()
        cur.execute(sql_clean)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
        # 转为 list[dict]
        result = [ {cols[i]: row[i] for i in range(len(cols))} for row in rows ]
        return True, result
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)}"

# ---- 主流程 ----
def main():
    print(f"[Path] ROOT={ROOT}")
    print(f"[Path] DB={DB_PATH}")
    print(f"[Path] SAMPLES={SAMPLES_PATH}")
    print(f"[Path] OUT={OUT_PATH}")

    if not os.path.exists(SAMPLES_PATH):
        raise FileNotFoundError(f"未找到 samples.jsonl：{SAMPLES_PATH}")

    conn = open_db(DB_PATH)

    total, ok_cnt, err_cnt = 0, 0, 0
    with open(SAMPLES_PATH, "r", encoding="utf-8") as fin, \
         open(OUT_PATH, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            try:
                rec = json.loads(line)
            except Exception as e:
                err = f"JSONDecodeError: {str(e)}"
                out = {
                    "id": None,
                    "question": None,
                    "sql": None,
                    "level": None,
                    "result": {"error": err}
                }
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                err_cnt += 1
                continue

            rid = rec.get("id", total)
            q   = rec.get("question")
            sql = rec.get("sql")
            lvl = rec.get("level")

            ok, payload = run_sql(conn, sql if sql is not None else "")
            if ok:
                ok_cnt += 1
                out = {"id": rid, "question": q, "sql": sql, "level": lvl, "result": payload}
            else:
                err_cnt += 1
                out = {"id": rid, "question": q, "sql": sql, "level": lvl, "result": {"error": payload}}

            # 写出一行 JSONL
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")

            # 控制台简要进度
            state = "OK" if ok else "ERR"
            print(f"[{state}] id={rid}")

    conn.close()
    print(f"完成：共 {total} 条，成功 {ok_cnt}，失败 {err_cnt}")
    print(f"输出文件：{OUT_PATH}")

if __name__ == "__main__":
    main()
