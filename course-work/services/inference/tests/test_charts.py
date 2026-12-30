"""Unit tests for seaborn chart rendering and chart storage."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.charts import ChartError, ChartStore, chart_store, render_chart


def sample_rows() -> list[dict[str, object]]:
    return [
        {"month": "2015-06-01T00:00:00+00:00", "purchases": 5043},
        {"month": "2015-07-01T00:00:00+00:00", "purchases": 5802},
        {"month": "2015-08-01T00:00:00+00:00", "purchases": 4632},
    ]


@pytest.mark.parametrize("chart_type", ["bar", "line", "scatter"])
def test_render_chart_returns_png_for_supported_chart_types(chart_type: str) -> None:
    png, metadata = render_chart(
        ["month", "purchases"],
        sample_rows(),
        chart_type=chart_type,
        x="month",
        y="purchases",
        title="Purchases per month",
    )
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 1000
    assert metadata["chart_type"] == chart_type
    assert metadata["x"] == "month"
    assert metadata["y"] == "purchases"
    assert metadata["title"] == "Purchases per month"
    assert metadata["rows_used"] == 3


def test_render_chart_supports_hue_and_labels() -> None:
    rows = [
        {"month": "June", "event_type": "view", "count": 100},
        {"month": "June", "event_type": "transaction", "count": 10},
        {"month": "July", "event_type": "view", "count": 120},
        {"month": "July", "event_type": "transaction", "count": 12},
    ]
    png, metadata = render_chart(
        ["month", "event_type", "count"],
        rows,
        chart_type="bar",
        x="month",
        y="count",
        hue="event_type",
        x_label="Month",
        y_label="Events",
    )
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert metadata["hue"] == "event_type"
    assert metadata["rows_used"] == 4


def test_render_chart_rejects_bad_input() -> None:
    with pytest.raises(ChartError):
        render_chart([], [], chart_type="bar", x="x", y="y")
    with pytest.raises(ChartError):
        render_chart(["x", "y"], sample_rows(), chart_type="pie", x="x", y="y")
    with pytest.raises(ChartError):
        render_chart(["x", "y"], sample_rows(), chart_type="bar", x="missing", y="y")
    with pytest.raises(ChartError):
        render_chart(
            ["x", "y"],
            [{"x": "June", "y": "not-a-number"}],
            chart_type="bar",
            x="x",
            y="y",
        )


def test_chart_store_returns_metadata_and_evicts_old_entries() -> None:
    store = ChartStore(max_items=2)
    first = store.save(b"a", {"title": "First", "chart_type": "bar", "x": "x", "y": "y",
                              "hue": None, "rows_used": 1})
    assert first["url"] == f"/api/v1/charts/{first['id']}.png"
    assert first["markdown"] == f"![First]({first['url']})"
    second = store.save(b"b", {"title": "Second", "chart_type": "line", "x": "x", "y": "y",
                                "hue": None, "rows_used": 1})
    third = store.save(b"c", {"title": "Third", "chart_type": "scatter", "x": "x", "y": "y",
                               "hue": None, "rows_used": 1})
    assert store.get(first["id"]) is None
    assert store.get(second["id"]) is not None
    assert store.get(third["id"]) is not None
    assert store.get("missing") is None


def test_chart_store_escapes_brackets_in_markdown_title() -> None:
    store = ChartStore()
    saved = store.save(
        b"png",
        {
            "title": "Purchases [2015]",
            "chart_type": "line",
            "x": "month",
            "y": "purchases",
            "hue": None,
            "rows_used": 1,
        },
    )
    assert saved["markdown"] == (
        f"![Purchases (2015)]({saved['url']})"
    )


def test_chart_png_endpoint_serves_stored_chart_and_404_for_missing() -> None:
    from app.main import get_chart

    png = b"\x89PNG\r\n\x1a\nchart-bytes"
    saved = chart_store.save(
        png,
        {
            "title": "Purchases",
            "chart_type": "bar",
            "x": "month",
            "y": "purchases",
            "hue": None,
            "rows_used": 1,
        },
    )
    response = get_chart(saved["id"])
    assert response.status_code == 200
    assert response.media_type == "image/png"
    assert response.body == png
    assert "max-age=300" in response.headers["cache-control"]
    with pytest.raises(HTTPException) as exc_info:
        get_chart("missing-chart-id")
    assert exc_info.value.status_code == 404
