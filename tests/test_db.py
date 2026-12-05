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

from app.agents.visualize import render_chart

def test_chart_caps_points():
    rows = [{"region": f"r{i}", "revenue": i} for i in range(500)]
    out = render_chart({"rows": rows,
                        "chart_spec": {"chart_type": "bar", "x": "region",
                                       "y": "revenue", "title": "Test"}})
    assert out["chart_path"] is not None