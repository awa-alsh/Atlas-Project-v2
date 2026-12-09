"""Run the one validation of spec V2.0.23 and print each model's monthly returns.

    .\\.venv\\Scripts\\python.exe scripts\\validate_bundle_models.py

It refuses to run a second time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.validation.model_check import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/snapshot")
    parser.add_argument("--bundle", default="research/ml_inbox/colab_t4_20261209")
    args = parser.parse_args()
    snapshot = Path(args.data)
    root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    body = run(root, Path(args.bundle), say=lambda line: print(line, flush=True))
    print(f"\nwindow {body['window'][0][:10]} to {body['window'][1][:10]}; candidates validated so far {body['validated_so_far']}")
    for model in body["models"]:
        found = model["validation"]
        months = found["monthly_returns"]
        print(f"\n{model['family']} {model['objective']} {model['timeframe']} hold {model['hold']} min, stop {model['stop_pips']} at 3:1: {found['status']}, "
              f"{found['closed_trades']} trades, {found['positive_months']} of {found['months']} months positive, max drawdown {found['max_drawdown']}")
        print("  " + ", ".join(f"{month} {100 * value:+.2f}%" for month, value in months.items() if value is not None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
