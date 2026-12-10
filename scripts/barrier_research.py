"""Run one stage of direct barrier research (spec V2.0.24) on the pre-2024 candles.

    .\\.venv\\Scripts\\python.exe scripts\\barrier_research.py --stage pilot

Every variant goes through the idea screen and is counted; every set of random
baselines and every cost attribution is counted as an experiment. The stage's
measurements are written to research/barriers/<stage>/, with REPORT.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.atlas_core.accounting import research_count  # noqa: E402
from atlas.local_research.evaluate import DiscoveryContext  # noqa: E402
from atlas.local_research.screen import DEFAULT_DIR as SCREEN_DIR  # noqa: E402
from atlas.local_research.screen import SCREEN_FOLDS, luck_hurdle  # noqa: E402
from atlas.research_engine import barriers  # noqa: E402

MEMORY_DB = ROOT / "research" / "memory" / "memory.sqlite"
STAGES = {
    "pilot": ("Barrier research: pilot (H4)", barriers.pilot_blocks),
    "breadth": ("Barrier research: the owner's list of entries on H1, H4 and D", barriers.breadth_blocks),
    "rejected": ("Barrier research: signals the relationship test turned down", lambda: barriers.rejected_blocks(MEMORY_DB)),
    "batch_a": ("Barrier research: Batch A (month-end displacement + H4 |z| fade)", barriers.batch_a_blocks),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--snapshot", default=str(ROOT / "data" / "snapshot" / "parquet"))
    parser.add_argument("--seeds", type=int, default=barriers.BASELINE_SEEDS)
    parser.add_argument("--report-only", action="store_true", help="rewrite REPORT.md from the stage's saved results; nothing is simulated or counted")
    args = parser.parse_args()
    title, make = STAGES[args.stage]
    blocks = make()
    out_dir = ROOT / barriers.DEFAULT_DIR / args.stage
    out_dir.mkdir(parents=True, exist_ok=True)
    screen_dir = ROOT / SCREEN_DIR
    if args.stage == "batch_a" and not args.report_only:
        key, new = barriers.record_batch_a_allocation(screen_dir)
        print(f"allocation {'recorded' if new else 'already counted'} as {key}; N is {research_count(screen_dir):,}", flush=True)
    if args.report_only:
        results = [json.loads((out_dir / f"{block.name}.json").read_text(encoding="utf-8")) for block in blocks]
        n = json.loads((out_dir / "stage.json").read_text(encoding="utf-8"))["N_after"]
        (out_dir / "REPORT.md").write_text("\n".join(barriers.report_lines(title, results, luck_hurdle(n), n)), encoding="utf-8")
        print(f"rewrote {out_dir / 'REPORT.md'} from {len(results)} saved blocks")
        return 0
    timeframes = sorted({block.signal.timeframe for block in blocks})
    started = time.perf_counter()
    stamp = lambda: datetime.now(timezone.utc).strftime("%H:%M:%S")  # noqa: E731
    print(f"{stamp()}Z loading 2010-2023 EUR_USD candles for {', '.join(timeframes)}; N is {research_count(screen_dir):,}", flush=True)
    context = DiscoveryContext.from_snapshot(Path(args.snapshot), timeframes=timeframes, folds=SCREEN_FOLDS)
    tapes = barriers.Tapes(context)
    print(f"{stamp()}Z loaded in {time.perf_counter() - started:.0f} s; {sum(len(block.candidates()) for block in blocks)} variants in {len(blocks)} blocks", flush=True)
    results = []
    for block in blocks:
        began = time.perf_counter()
        results.append(barriers.run_block(context, block, tapes=tapes, screen_dir=screen_dir, out_dir=out_dir, seeds=args.seeds, say=lambda line: print(f"{stamp()}Z {line}", flush=True)))
        print(f"{stamp()}Z {block.name}: {len(results[-1]['variants'])} variants in {time.perf_counter() - began:.0f} s", flush=True)
    n = research_count(screen_dir)
    lines = barriers.report_lines(title, results, luck_hurdle(n), n)
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "stage.json").write_text(json.dumps({"stage": args.stage, "blocks": [result["block"] for result in results], "N_after": n, "luck_hurdle_t": luck_hurdle(n),
                                                    "seconds": round(time.perf_counter() - started, 1), "finished_utc": datetime.now(timezone.utc).isoformat()}, indent=1), encoding="utf-8")
    print(f"{stamp()}Z done in {time.perf_counter() - started:.0f} s; N {n:,}, hurdle {luck_hurdle(n):.2f}; report {out_dir / 'REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
