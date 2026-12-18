"""Load ``code/main.py`` as ``end_to_end_distributed.main``.

The capstone keeps its implementation in ``code/main.py``.  Importing that
file through a top-level ``code`` package would shadow the stdlib ``code``
module, so this loader executes the file under this package's name and
re-exports its symbols.  Spawned workers pickle functions under
``end_to_end_distributed.main`` and re-import this package in the child
process.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "code" / "main.py"

spec = importlib.util.spec_from_file_location(__name__, _SOURCE)
if spec is None or spec.loader is None:
    raise ImportError(f"cannot load implementation from {_SOURCE}")
code = spec.loader.get_code(__name__)
if code is None:
    raise ImportError(f"cannot load implementation from {_SOURCE}")
exec(code, globals())
