import re


FORBIDDEN_SQL = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|replace)\b", re.IGNORECASE)


def strip_code_fence(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def extract_sql(text):
    text = strip_code_fence(text)
    for prefix in ["SQL:", "Query:", "Answer:"]:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    if ";" in text:
        text = text.split(";", 1)[0].strip() + ";"
    return text.strip()


def normalize_sql(sql):
    sql = extract_sql(sql)
    sql = re.sub(r"\s+", " ", sql).strip()
    if sql.endswith(";"):
        sql = sql[:-1].strip()
    return sql


def is_read_only_sql(sql):
    normalized = normalize_sql(sql).strip().lower()
    if not normalized:
        return False
    if not (normalized.startswith("select") or normalized.startswith("with")):
        return False
    if FORBIDDEN_SQL.search(normalized):
        return False
    return True


def has_order_by(sql):
    return bool(re.search(r"\border\s+by\b", sql, flags = re.IGNORECASE))

