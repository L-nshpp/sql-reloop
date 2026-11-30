"""Distinguish an exhausted SQL budget from transport/system failures."""

SQL_TIMEOUT_STATUSES = {"pending_timeout", "validation_timeout"}


def is_sql_execution_timeout(exc):
    message = str(exc).lower()
    sqlstate = getattr(exc, "pgcode", None) or getattr(exc, "sqlstate", None)
    return (sqlstate == "57014" and "statement timeout" in message) or (
        isinstance(exc, TimeoutError) and message.startswith("execution wall time exceeded ")
    )


def is_sql_timeout_endpoint(endpoint):
    return (
        endpoint.get("status") in SQL_TIMEOUT_STATUSES
        and endpoint.get("timeout_kind") == "sql_execution"
        and endpoint.get("failed_side") in {"base", "candidate", "optimized"}
        and endpoint.get("failed_phase") in {"qep", "validation", "warmup", "measurement"}
    )
