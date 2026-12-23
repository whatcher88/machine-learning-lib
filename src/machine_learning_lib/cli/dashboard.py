"""Map the dashboard arguments and open the page."""

import webbrowser
from pathlib import Path

from .. import api


def arguments(parser):
    parser.add_argument(
        "--wandb",
        metavar="ENTITY/PROJECT",
        help="W&B project to read. By default the one in mlproject.yaml",
    )
    parser.add_argument("--output", type=Path, help="HTML file to write")
    parser.add_argument("--open", action="store_true", help="Open the page in the browser")


def execute(kwargs):
    show = kwargs.pop("open")
    body = api.dashboard(**kwargs)
    if show:
        webbrowser.open(Path(body["path"]).as_uri())
    return body
