"""Make the service package importable when pytest is run from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path

INFERENCE_ROOT = Path(__file__).resolve().parents[1]
if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))
