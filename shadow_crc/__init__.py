"""SHADOW-CRC receiver-side conformal defense.

Importing this package adds the vendored GOSC simulator (``third_party/gosc``)
to ``sys.path``. GOSC stays under its own MIT license; this repository's MIT
license covers the rest of the tree.
"""
import sys
from pathlib import Path

_GOSC_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "gosc"
_gosc = str(_GOSC_ROOT)
if _GOSC_ROOT.is_dir() and _gosc not in sys.path:
    sys.path.insert(0, _gosc)
