def validate_readonly_sql(sql: str, max_limit: int = 50) -> str:
    """Validate that sql is a single read-only SELECT/WITH query and cap LIMIT.

    Rules:
    - Reject empty queries, SQL comments (-- or /* */), and multi-statement queries (;).
    - Permit only queries starting with SELECT or WITH.
    - Block mutating/admin keywords outside string literals:
      INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, REPLACE, TRUNCATE,
      ATTACH, DETACH, PRAGMA, VACUUM, REINDEX, GRANT, REVOKE,
      BEGIN, COMMIT, ROLLBACK, SAVEPOINT, RELEASE, EXPLAIN, LOAD_EXTENSION.
    - Require positive integer LIMIT and auto-cap top-level LIMIT to max_limit
      (appending 'LIMIT <max_limit>' if no top-level LIMIT is present).
    """
    # TODO: Implement string-aware SQL scanning, keyword blocking, and LIMIT auto-capping.
    raise NotImplementedError("Implement validate_readonly_sql")


if __name__ == "__main__":
    print(validate_readonly_sql("SELECT id, name FROM customers"))
    print(validate_readonly_sql("SELECT * FROM orders LIMIT 500;", max_limit=25))
