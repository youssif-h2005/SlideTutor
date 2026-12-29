"""Which visitor's folder the current thread is working in.

Streamlit runs every visitor's session in its own thread inside one process,
so a plain module-level path would be shared: one visitor's run could point
the storage modules at another visitor's folder halfway through a rerun.
Each thread therefore carries its own workspace root, and every storage
module asks this module where it is.

``tenant.activate()`` sets it. With nothing set (the tests, a script), the
modules fall back to their old default paths under ``user_data/``.
"""

import contextvars
from pathlib import Path

_root = contextvars.ContextVar("slidetutor_workspace_root", default=None)


def set_root(path):
    """Point this thread at one visitor's folder (None restores the default)."""

    _root.set(Path(path) if path else None)


def get_root():
    """This thread's visitor folder, or None for the default."""

    return _root.get()


def path(*parts):
    """A path inside this thread's visitor folder, or None if unset."""

    root = get_root()

    if root is None:
        return None

    return root.joinpath(*parts)
