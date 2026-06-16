from __future__ import annotations

from pathlib import Path
import sys


TFG_ROOT = Path(__file__).resolve().parents[1]
if str(TFG_ROOT) not in sys.path:
    sys.path.insert(0, str(TFG_ROOT))

from alertas_tfg.train_cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
