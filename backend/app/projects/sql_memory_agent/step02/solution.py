import re


_FORBIDDEN_KEYWORDS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "GRANT",
        "REVOKE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "EXPLAIN",
        "LOAD_EXTENSION",
    }
)


def _mask_literals_and_strip_trailing_semicolon(sql: str) -> tuple[str, str, list[int]]:
    """Strip one optional trailing semicolon and return (cleaned_sql, masked_sql, paren_depths)."""
    text = sql.strip()
    if not text:
        raise ValueError("SQL query must not be empty")

    n = len(text)
    masked: list[str] = []
    depths: list[int] = []
    semicolons: list[int] = []
    quote: str | None = None
    depth = 0
    i = 0

    while i < n:
        ch = text[i]
        if quote is not None:
            masked.append(" ")
            depths.append(depth)
            if ch == quote:
                if i + 1 < n and text[i + 1] == quote:
                    masked.append(" ")
                    depths.append(depth)
                    i += 2
                    continue
                quote = None
            i += 1
            continue

        if ch in ("'", '"'):
            quote = ch
            masked.append(" ")
            depths.append(depth)
            i += 1
            continue

        if ch == "-" and i + 1 < n and text[i + 1] == "-":
            raise ValueError("SQL comments are not allowed in read-only sandbox")
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            raise ValueError("SQL block comments are not allowed in read-only sandbox")

        if ch == "(":
            depth += 1
            masked.append(ch)
            depths.append(depth)
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced parentheses in SQL query")
            masked.append(ch)
            depths.append(depth)
        else:
            if ch == ";":
                semicolons.append(i)
            masked.append(ch)
            depths.append(depth)
        i += 1

    if quote is not None:
        raise ValueError("Unterminated literal in SQL query")
    if depth != 0:
        raise ValueError("Unbalanced parentheses in SQL query")

    if semicolons:
        if len(semicolons) > 1 or semicolons[0] != n - 1:
            raise ValueError("Multiple SQL statements are not allowed")
        text = text[:-1].rstrip()
        masked = masked[: len(text)]
        depths = depths[: len(text)]

    if not text:
        raise ValueError("SQL query must not be empty")

    return text, "".join(masked), depths


def validate_readonly_sql(sql: str, max_limit: int = 50) -> str:
    """Validate that sql is a single read-only SELECT/WITH query and cap LIMIT."""
    if not isinstance(sql, str):
        raise ValueError("SQL query must be a string")
    if max_limit < 1:
        raise ValueError("max_limit must be at least 1")

    cleaned, masked, depths = _mask_literals_and_strip_trailing_semicolon(sql)

    if not re.match(r"^\s*(SELECT|WITH)\b", masked, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH statements are permitted")

    for token in re.findall(r"\b[A-Z_][A-Z0-9_]*\b", masked.upper()):
        if token in _FORBIDDEN_KEYWORDS:
            raise ValueError(f"Forbidden SQL keyword detected: {token}")

    limit_match = re.search(
        r"\bLIMIT\s+(-?\d+)(?:\s+OFFSET\s+\d+)?\s*$",
        masked,
        re.IGNORECASE,
    )
    if limit_match and depths[limit_match.start()] == 0:
        limit_val = int(limit_match.group(1))
        if limit_val <= 0:
            raise ValueError("LIMIT must be a positive integer")
        if limit_val > max_limit:
            start, end = limit_match.span(1)
            cleaned = f"{cleaned[:start]}{max_limit}{cleaned[end:]}"
        return cleaned

    if re.search(r"\bLIMIT\b", masked[max(0, len(masked) - 40) :], re.IGNORECASE):
        tail_match = re.search(r"\bLIMIT\b(.*)$", masked, re.IGNORECASE)
        if tail_match and depths[tail_match.start()] == 0:
            raise ValueError("LIMIT must specify a positive integer")

    return f"{cleaned} LIMIT {max_limit}"


if __name__ == "__main__":
    q1 = validate_readonly_sql("SELECT id, name FROM customers")
    assert q1 == "SELECT id, name FROM customers LIMIT 50"

    q2 = validate_readonly_sql("SELECT * FROM orders LIMIT 500;", max_limit=25)
    assert q2 == "SELECT * FROM orders LIMIT 25"

    q3 = validate_readonly_sql("SELECT * FROM orders WHERE status = 'delete' LIMIT 5")
    assert q3 == "SELECT * FROM orders WHERE status = 'delete' LIMIT 5"

    for bad in [
        "SELECT * FROM customers; DROP TABLE customers;",
        "DELETE FROM orders",
        "UPDATE customers SET tier = 'enterprise'",
        "INSERT INTO tickets VALUES (9, 1, 'x', 'open')",
        "ATTACH DATABASE '/tmp/x.db' AS x",
        "PRAGMA table_info(customers)",
    ]:
        try:
            validate_readonly_sql(bad)
            raise AssertionError(f"Should have blocked: {bad}")
        except ValueError:
            pass
    print("Validated safe SQL samples:", q1, "|", q2)
