"""Make the repo root importable so `import llm` works under pytest.

Under unittest the repo root is already on sys.path when running
`python -m unittest discover` from the project root; this file is a no-op
safety net for other invocation styles.
"""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
