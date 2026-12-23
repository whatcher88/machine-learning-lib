"""Put the data, style and code in one HTML file that opens without a server."""

import json
from importlib.resources import files


def render(data: dict) -> str:
    """Return a page that makes no network requests."""
    folder = files(__package__) / "assets"
    # Escape < so that no saved text can close the script element.
    body = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    parts = {
        "/*STYLE*/": (folder / "page.css").read_text("utf-8"),
        "/*DATA*/": body,
        "/*SCRIPT*/": (folder / "page.js").read_text("utf-8"),
    }
    rest, page = (folder / "page.html").read_text("utf-8"), []
    # Split at each marker once, so text inside a part is never replaced.
    for marker, text in parts.items():
        before, _, rest = rest.partition(marker)
        page += [before, text]
    return "".join([*page, rest])
