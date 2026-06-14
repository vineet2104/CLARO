from pathlib import Path
import sys

_THIS_DIR = Path(__file__).resolve().parent
_THIRD_PARTY_DIR = _THIS_DIR / "third_party"

if str(_THIRD_PARTY_DIR) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY_DIR))