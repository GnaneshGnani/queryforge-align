import math
import sqlite3
from pathlib import Path

from eval.normalize import has_order_by, is_read_only_sql, normalize_sql


def normalize_value(value):
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return round(value, 6)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors = "replace")
    return str(value).strip().lower()


def normalize_rows(rows, ordered = False):
    normalized = [tuple(normalize_value(value) for value in row) for row in rows]
    if ordered:
        return normalized
    return sorted(normalized, key = lambda row: repr(row))


def execute_sql(db_path, sql, timeout_ops = 1000000, max_result_rows = 10000):
    sql = normalize_sql(sql)
    if not is_read_only_sql(sql):
        return {
            "ok": False,
            "sql": sql,
            "rows": [],
            "error": "unsafe_or_not_select",
        }
    db_path = Path(db_path)
    uri = "file:%s?mode=ro" % db_path
    connection = sqlite3.connect(uri, uri = True)
    steps = {"count": 0}

    def progress_handler():
        steps["count"] += 1
        if steps["count"] > timeout_ops:
            return 1
        return 0

    try:
        connection.set_progress_handler(progress_handler, 100)
        cursor = connection.execute(sql)
        rows = cursor.fetchmany(max_result_rows + 1)
        if len(rows) > max_result_rows:
            return {
                "ok": False,
                "sql": sql,
                "rows": [],
                "error": "too_many_rows",
            }
        return {
            "ok": True,
            "sql": sql,
            "rows": rows,
            "error": None,
        }
    except sqlite3.Error as error:
        return {
            "ok": False,
            "sql": sql,
            "rows": [],
            "error": str(error),
        }
    finally:
        connection.close()


def compare_sql(db_path, predicted_sql, gold_sql, timeout_ops = 1000000):
    gold = execute_sql(db_path, gold_sql, timeout_ops = timeout_ops)
    predicted = execute_sql(db_path, predicted_sql, timeout_ops = timeout_ops)
    ordered = has_order_by(gold_sql)
    if not gold["ok"]:
        return {
            "correct": False,
            "predicted_ok": predicted["ok"],
            "gold_ok": False,
            "predicted_error": predicted["error"],
            "gold_error": gold["error"],
            "predicted_rows": 0,
            "gold_rows": 0,
        }
    if not predicted["ok"]:
        return {
            "correct": False,
            "predicted_ok": False,
            "gold_ok": True,
            "predicted_error": predicted["error"],
            "gold_error": None,
            "predicted_rows": 0,
            "gold_rows": len(gold["rows"]),
        }
    predicted_rows = normalize_rows(predicted["rows"], ordered = ordered)
    gold_rows = normalize_rows(gold["rows"], ordered = ordered)
    return {
        "correct": predicted_rows == gold_rows,
        "predicted_ok": True,
        "gold_ok": True,
        "predicted_error": None,
        "gold_error": None,
        "predicted_rows": len(predicted_rows),
        "gold_rows": len(gold_rows),
    }


def score_candidate(row, sql, timeout_ops = 1000000):
    comparison = compare_sql(row["db_path"], sql, row["sql"], timeout_ops = timeout_ops)
    if comparison["correct"]:
        score = 2.0
    elif comparison["predicted_ok"]:
        score = 1.0
    else:
        score = 0.0
    return score, comparison

