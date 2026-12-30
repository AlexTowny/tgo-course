"""Simple seaborn chart rendering and in-memory chart storage."""

from __future__ import annotations

import io
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

CHART_TYPES = ("bar", "line", "scatter")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T].*)?$")


class ChartError(ValueError):
    """Raised when a chart specification or query result cannot be plotted."""


@dataclass(frozen=True)
class StoredChart:
    """One rendered PNG chart and its public metadata."""

    chart_id: str
    png: bytes
    metadata: dict[str, Any]


class ChartStore:
    """Small thread-safe in-memory store for request charts.

    Charts are intentionally ephemeral: they are rendered during the request,
    returned in the response metadata, and served by ``/api/v1/charts/{id}.png``
    while the inference service is running.
    """

    def __init__(self, max_items: int = 128) -> None:
        self._max_items = max_items
        self._items: OrderedDict[str, StoredChart] = OrderedDict()
        self._lock = threading.Lock()

    def save(self, png: bytes, metadata: dict[str, Any]) -> dict[str, Any]:
        chart_id = uuid.uuid4().hex
        public_metadata = dict(metadata)
        public_metadata["id"] = chart_id
        public_metadata["url"] = f"/api/v1/charts/{chart_id}.png"
        title = str(public_metadata.get("title") or "Chart").replace("[", "(").replace("]", ")")
        public_metadata["markdown"] = f"![{title}]({public_metadata['url']})"
        stored = StoredChart(chart_id=chart_id, png=png, metadata=public_metadata)
        with self._lock:
            self._items[chart_id] = stored
            while len(self._items) > self._max_items:
                self._items.popitem(last=False)
        return dict(public_metadata)

    def get(self, chart_id: str) -> StoredChart | None:
        with self._lock:
            return self._items.get(chart_id)


chart_store = ChartStore()


def _prepare_dataframe(
    columns: list[str],
    rows: list[dict[str, Any]],
    *,
    x: str,
    y: str,
    hue: str | None,
) -> pd.DataFrame:
    if not rows:
        raise ChartError("The query returned no rows to plot")
    frame = pd.DataFrame(rows)
    available = set(frame.columns) | set(columns)
    for name in (x, y):
        if name not in available:
            raise ChartError(
                f"Column {name!r} is not in the query result; available columns: "
                f"{sorted(available)}"
            )
    if hue and hue not in available:
        raise ChartError(
            f"Hue column {hue!r} is not in the query result; available columns: "
            f"{sorted(available)}"
        )
    frame = frame.copy()
    frame[y] = pd.to_numeric(frame[y], errors="coerce")
    frame = frame.dropna(subset=[y])
    if frame.empty:
        raise ChartError(f"Column {y!r} does not contain numeric values to plot")

    # Convert ISO date strings returned by psycopg into datetime values so that
    # seaborn plots time series on a proper time axis instead of as categories.
    x_values = frame[x].dropna()
    if not x_values.empty and all(isinstance(value, str) for value in x_values):
        if all(_ISO_DATE_RE.match(value) for value in x_values):
            try:
                frame[x] = pd.to_datetime(frame[x], utc=True, errors="coerce")
            except (TypeError, ValueError):
                pass
    if hue:
        frame[hue] = frame[hue].fillna("(null)")
    return frame


def render_chart(
    columns: list[str],
    rows: list[dict[str, Any]],
    *,
    chart_type: str,
    x: str,
    y: str,
    hue: str | None = None,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Render a simple seaborn chart and return PNG bytes plus metadata."""
    normalized_type = (chart_type or "").strip().lower()
    if normalized_type not in CHART_TYPES:
        raise ChartError(
            f"Unsupported chart_type {chart_type!r}; use one of: {', '.join(CHART_TYPES)}"
        )
    if not isinstance(x, str) or not x.strip():
        raise ChartError("generate_chart requires a non-empty string 'x' column name")
    if not isinstance(y, str) or not y.strip():
        raise ChartError("generate_chart requires a non-empty string 'y' column name")
    x = x.strip()
    y = y.strip()
    hue = hue.strip() if isinstance(hue, str) and hue.strip() else None
    frame = _prepare_dataframe(columns, rows, x=x, y=y, hue=hue)

    chart_title = (title or "").strip() or f"{y} by {x}"
    with sns.axes_style("whitegrid"):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        try:
            kwargs: dict[str, Any] = {"data": frame, "x": x, "y": y}
            if hue:
                kwargs["hue"] = hue
            if normalized_type == "bar":
                sns.barplot(**kwargs, estimator="sum", errorbar=None, ax=ax)
            elif normalized_type == "line":
                sns.lineplot(**kwargs, estimator="mean", errorbar=None, marker="o", ax=ax)
            else:
                sns.scatterplot(**kwargs, ax=ax)
            ax.set_title(chart_title)
            ax.set_xlabel((x_label or "").strip() or x)
            ax.set_ylabel((y_label or "").strip() or y)
            if pd.api.types.is_datetime64_any_dtype(frame[x]):
                fig.autofmt_xdate(rotation=45)
            elif normalized_type == "bar" and frame[x].nunique() > 5:
                for tick in ax.get_xticklabels():
                    tick.set_rotation(30)
                    tick.set_ha("right")
            fig.tight_layout()
            output = io.BytesIO()
            fig.savefig(output, format="png", dpi=110, bbox_inches="tight")
        finally:
            plt.close(fig)

    metadata = {
        "title": chart_title,
        "chart_type": normalized_type,
        "x": x,
        "y": y,
        "hue": hue,
        "rows_used": int(len(frame)),
    }
    return output.getvalue(), metadata
