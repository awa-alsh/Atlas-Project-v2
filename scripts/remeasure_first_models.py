"""One-off, 9 December 2026: measure by rank how well the first trained models' predictions matched outcomes.

The first 14 models of the research engine (spec V2.0.17 as first built) were trained without limits on outliers,
and their match with outcomes was recorded as a plain correlation. The label and most features are ratios to a
recent range, so on a bar with almost no range they are hundreds of times their usual size. On hourly bars the
recorded figure was then one or two such bars: +0.346 and +0.464 where the rank correlation is +0.026 and -0.003.

For each of those models this script:

- reads its stored out-of-sample predictions and compares them with the same labels again, by rank;
- adds that to research memory as a finding of stage "diagnosis";
- shows the rank correlation in the hypothesis's summary, keeping the plain one beside it;
- marks the ridge models on hourly bars as an implementation defect: they were fitted to a few bars.

Nothing is retrained, nothing is deleted, no status changes, and the count of everything tried does not change.
Models trained with limits (their definition has "limits") are left alone. Running it twice changes nothing.

Run it with the research engine stopped: memory has one writer.

    .\\.venv\\Scripts\\python.exe scripts\\remeasure_first_models.py --data data\\snapshot
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.atlas_core.timealign import ns  # noqa: E402
from atlas.research_engine import learning  # noqa: E402
from atlas.research_engine.engine import MEMORY_DIR, history_loader  # noqa: E402
from atlas.research_engine.memory import Memory  # noqa: E402

DEFECT = "implementation defect: fitted to a few bars with almost no range; trained again with limits on outliers"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data") / "snapshot")
    parser.add_argument("--memory", type=Path, default=MEMORY_DIR)
    args = parser.parse_args()
    root = args.data / "parquet" if (args.data / "parquet").is_dir() else args.data
    memory = Memory(args.memory)
    store = learning.use_store(args.memory / "predictions")
    load = history_loader(root)
    labels_by_claim: dict = {}
    changed = 0
    for found in memory.conn.execute("SELECT id FROM hypotheses WHERE source LIKE 'ml_%' ORDER BY id").fetchall():
        row = memory.get(found[0])
        definition, summary = row["definition"], row["summary"]
        if definition.get("limits") or not summary or "expression_id" not in summary or "information_plain_correlation" in summary:
            continue
        timeframe, hold = definition["timeframe"], int(definition["hold"])
        if (timeframe, hold) not in labels_by_claim:
            base, tape = load(timeframe)
            labels_by_claim[(timeframe, hold)] = learning.move_labels(base, tape, hold)
        labels = labels_by_claim[(timeframe, hold)]
        loaded = store.load(summary["expression_id"])
        if loaded is None:
            print(f"{row['id']}: no stored predictions; left as it is")
            continue
        stamps, values = loaded
        closes = (labels["decision_ns"] // 1000) * 1000
        at = np.minimum(np.searchsorted(stamps, closes), len(stamps) - 1)
        predicted = np.where(stamps[at] == closes, values[at], np.nan)
        ranked, largest = {}, {}
        for name, _, test_start, test_end in definition["periods"]:
            inside = (labels["decision_ns"] >= ns(datetime.fromisoformat(test_start))) & (labels["decision_ns"] <= ns(datetime.fromisoformat(test_end)))
            ranked[name] = learning._information(predicted[inside], labels["target"][inside])
            seen = inside & np.isfinite(predicted) & np.isfinite(labels["target"])
            largest[name] = {"label": float(np.abs(labels["target"][seen]).max()), "prediction": float(np.abs(predicted[seen]).max())} if seen.any() else None
        plain = summary.get("information")
        defect = definition["model"] == "ridge" and timeframe == "H1"
        memory.add_finding(row["id"], "diagnosis", {
            "what": "prediction against outcome measured again by rank; the first figure was a plain correlation, which one bar with almost no range can decide",
            "rank_correlation": ranked, "plain_correlation": plain, "largest_absolute_values": largest, "outliers_limited_in_training": False,
            "implementation_defect": defect,
        })
        memory.set_status(row["id"], row["status"], {**summary, "information": ranked, "information_plain_correlation": plain},
                          failure_kind=DEFECT if defect else row["failure_kind"])
        changed += 1
        shown = ", ".join(f"{name[1:]} {'none' if plain is None or plain.get(name) is None else format(plain[name], '+.3f')} -> {'none' if value is None else format(value, '+.3f')}"
                          for name, value in ranked.items())
        print(f"{row['id']} {definition['model']} {timeframe} {hold}m: {shown}{'  [marked as a defect]' if defect else ''}")
    memory.close()
    print(f"{changed} models measured again")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
