"""Display and export one figure without another data lookup."""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


class ImageUnavailable(RuntimeError):
    """The optional PNG engine or its browser is missing."""


@dataclass
class ChartResult:
    figure: Any
    data: pd.DataFrame
    width: int
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def show(self, **options):
        self.figure.show(**options)

    def to_json(self) -> str:
        return self.figure.to_json()

    def to_html(self) -> str:
        body = self.figure.to_html(
            full_html=False, include_plotlyjs=True, config={"displaylogo": False}
        )
        return (
            '<!doctype html><html><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'</head><body style="margin:0;min-width:{self.width}px">{body}</body></html>'
        )

    def to_png(self, *, scale=2) -> bytes:
        try:
            import kaleido  # noqa: F401
        except ImportError as exc:
            raise ImageUnavailable(
                "PNG export requires machine-learning-lib[charts] with Kaleido"
            ) from exc
        try:
            return self.figure.to_image(format="png", width=self.width, scale=scale)
        except (RuntimeError, ValueError, OSError) as exc:
            if any(
                name in str(exc).lower()
                for name in ("chrome", "chromium", "kaleido", "browser")
            ):
                raise ImageUnavailable(
                    "PNG export needs working Kaleido and Chrome or Chromium"
                ) from exc
            raise
