from app.db import run_query, MAX_ROWS

def test_large_result_is_capped():
    cols, rows, truncated = run_query(
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x < 5000) SELECT x FROM n"
    )
    assert len(rows) == MAX_ROWS
    assert truncated is True

def test_non_select_is_blocked():
    import pytest
    with pytest.raises(ValueError):
        run_query("DELETE FROM orders")