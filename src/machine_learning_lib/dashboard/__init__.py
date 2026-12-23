"""Read tracked runs and present them in one local HTML page."""

from .boards import arrange
from .page import render
from .reader import read_runs

__all__ = ["arrange", "read_runs", "render"]
