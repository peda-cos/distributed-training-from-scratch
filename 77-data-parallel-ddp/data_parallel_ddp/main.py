"""Load ``code/main.py`` as ``data_parallel_ddp.main``.

The spec keeps the implementation in ``code/main.py``.  Importing it through a
top-level ``code`` package would shadow the stdlib module of the same name, so
this loader executes the file with this module's name and re-exports its
symbols.  Spawned workers pickle functions under
``data_parallel_ddp.main`` and re-import this package in the child process.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "code" / "main.py"

spec = importlib.util.spec_from_file_location(__name__, _SOURCE)
if spec is None or spec.loader is None:
    raise ImportError(f"cannot load DDP implementation from {_SOURCE}")
code = spec.loader.get_code(__name__)
if code is None:
    raise ImportError(f"cannot load DDP implementation from {_SOURCE}")
exec(code, globals())
