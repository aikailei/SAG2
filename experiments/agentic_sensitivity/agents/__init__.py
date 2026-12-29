"""Agent loops: the fixed layer whose retrieval backend is swapped."""

from .agentic import run_agentic_cell
from .ircot import run_ircot_cell

__all__ = ["run_agentic_cell", "run_ircot_cell"]
