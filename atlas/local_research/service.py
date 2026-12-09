"""Continuous local search. One process writes the discovery ledger.

Worker processes only simulate. The parent proposes candidates, writes every
result and keeps the best-so-far records, so there is a single writer.

This search was stopped by spec V1.5.6 and may be resumed only by an owner
decision. Its last ledger, `research/discovery/discovery_v15.sqlite`, is kept
as a record and is what the report commands read. If the search is ever run
again under evaluator 2.0.0 it writes `research/discovery/discovery_v20.sqlite`,
pinned to the discovery score, the V2.0 cost model and the V2.0 trade floor.
Ledgers written by earlier versions stay on disk untouched; they are never read
for seeds.
"""

from __future__ import annotations

import json
import os
import random
import signal
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from atlas.atlas_core.instruments import RESEARCH_TIMEFRAMES, assert_research_timeframe
from atlas.atlas_core.metrics import (
    DAILY_BARS_PER_TRADE,
    MAX_DRAWDOWN_GATE,
    MIN_DISTINCT_YEARS,
    MIN_TRADES_PER_YEAR,
    OBJECTIVE_ID,
    SCORE_TARGET,
)
from atlas.atlas_core.rewards import HOLD_MINUTES, REWARD_RISKS, STOP_PIPS
from atlas.atlas_core.splits import DEFAULT_FOLDS
from atlas.atlas_core.version import EVALUATOR_VERSION
from atlas.hashing import content_hash
from atlas.local_research.dsl import COMBINED_FAMILIES, DIRECTION_MODES, FAMILIES, SEARCH_FAMILIES
from atlas.local_research.evaluate import (
    DISCOVERY_CONFIG,
    ENTRY_POLICY,
    TAIL_DAYS,
    WARMUP_BARS,
    DiscoveryContext,
    candidate_from_payload,
    cost_model_id,
    slice_key,
)
from atlas.local_research.ledger import Ledger
from atlas.local_research.search import (
    COVERAGE_PER_CELL,
    SLICES,
    TIMEFRAME_SHAPES,
    coverage_design,
    explore_candidate,
    neighbors,
)

LEDGER_NAME = "discovery_v20.sqlite"
ARTIFACT_DIR = "artifacts_v20"
STOP_FILE = "STOP"
SEED = 17
# Lineages refined on one visit to a slice, and how deep into the ranking a
# lineage may sit and still be refined. Qualified incumbents are always refined.
REFINE_LINEAGES = 3
REFINE_POOL = 8
EXPLORE_PER_VISIT = 6
EXPLORE_WHEN_IDLE = 24
M5_REFINE_ROUNDS = 3
BATCH_TARGET = 72

PHASE_COVERAGE_M5 = "coverage_m5"
PHASE_REFINE_M5 = "refine_m5"
PHASE_COVERAGE_OTHER = "coverage_other"
PHASE_OPEN = "open"


def default_ledger_path() -> Path:
    return Path("research") / "discovery" / LEDGER_NAME


def search_config_hash() -> str:
    """Everything that defines what this search scores and how it proposes."""
    return content_hash(
        {
            "engine": "local-discovery-v20",
            "objective": OBJECTIVE_ID,
            # The constants here define the search. The cost model a run is charged under, with its financing
            # schedule, is pinned separately in the ledger from the context that simulates it.
            "cost_model": cost_model_id(DISCOVERY_CONFIG),
            "evaluator": EVALUATOR_VERSION,
            "entry_policy": ENTRY_POLICY,
            "warmup_bars": WARMUP_BARS,
            "tail_days": TAIL_DAYS,
            "gates": {
                "max_drawdown": MAX_DRAWDOWN_GATE,
                "min_trades_per_year_m5_to_h4": MIN_TRADES_PER_YEAR,
                "daily_bars_per_trade": DAILY_BARS_PER_TRADE,
                "min_years": MIN_DISTINCT_YEARS,
                "target": SCORE_TARGET,
            },
            "folds": [(fold.fold_id, fold.test_start.isoformat(), fold.test_end.isoformat()) for fold in DEFAULT_FOLDS],
            "families": {name: {key: list(bounds) for key, bounds in spec.items()} for name, spec in FAMILIES.items()},
            "combined_families": list(COMBINED_FAMILIES),
            "combine_rule": "both_parts_agree_on_the_same_bar",
            "stops": list(STOP_PIPS),
            "reward_risks": list(REWARD_RISKS),
            "holds": list(HOLD_MINUTES),
            "directions": list(DIRECTION_MODES),
            "shapes": {name: {key: list(values) for key, values in shape.items()} for name, shape in TIMEFRAME_SHAPES.items()},
            "coverage_per_cell": COVERAGE_PER_CELL,
        }
    )


@dataclass(frozen=True)
class Proposal:
    candidate: dict
    origin: str
    parent_hash: str | None = None
    parent_score: float | None = None


class SearchPlan:
    """Decides what to try next from what the ledger already holds. Deterministic."""

    def __init__(self, ledger: Ledger, *, timeframes=RESEARCH_TIMEFRAMES, seed: int = SEED, slices=SLICES):
        self.ledger = ledger
        self.timeframes = tuple(assert_research_timeframe(name) for name in timeframes)
        if "M5" not in self.timeframes:
            raise ValueError("M5 is searched first and cannot be left out")
        self.other_timeframes = tuple(name for name in self.timeframes if name != "M5")
        self.seed = seed
        self.slices = tuple(slices)

    # ----- persisted progress ------------------------------------------

    @property
    def phase(self) -> str:
        return self.ledger.get_meta("phase", PHASE_COVERAGE_M5)

    def _set_phase(self, phase: str) -> None:
        self.ledger.set_state("phase", phase)
        self.ledger.set_state("cursor", "0")

    def _cursor(self) -> int:
        return int(self.ledger.get_meta("cursor", "0"))

    def _advance(self) -> bool:
        """Move to the next slice. True when a full round over the slices just ended."""
        cursor = self._cursor() + 1
        wrapped = cursor >= len(self.slices)
        self.ledger.set_state("cursor", str(0 if wrapped else cursor))
        return wrapped

    # ----- proposal kinds ----------------------------------------------

    def _coverage(self, timeframes, taken: set) -> list[Proposal]:
        known = self.ledger.known_hashes()
        proposals = []
        for timeframe in timeframes:
            for calendar in self.slices:
                for family in SEARCH_FAMILIES:
                    for candidate in coverage_design(calendar, timeframe, family, seed=self.seed):
                        digest = candidate["candidate_hash"]
                        if digest in known or digest in taken:
                            continue
                        taken.add(digest)
                        proposals.append(Proposal(candidate, "coverage"))
                        if len(proposals) >= BATCH_TARGET:
                            return proposals
        return proposals

    def refine(self, calendar: dict, timeframes, taken: set) -> list[Proposal]:
        """One coordinate step for the best lineages of a slice that still have untried neighbours."""
        seeds = [seed for seed in self.ledger.seeds(slice_key(calendar)) if seed["metrics"]["timeframe"] in timeframes]
        qualified = [seed for seed in seeds if seed["qualified"]]
        ranked = qualified + [seed for seed in seeds[:REFINE_POOL] if not seed["qualified"]]
        proposals = []
        refined = 0
        for seed in ranked:
            parent = candidate_from_payload(seed["metrics"])
            fresh = [
                item
                for item in neighbors(parent)
                if item["candidate_hash"] not in taken and not self.ledger.known(item["candidate_hash"])
            ]
            if not fresh:
                continue
            for item in fresh:
                taken.add(item["candidate_hash"])
                proposals.append(Proposal(item, "refine", seed["candidate_hash"], seed["score"]))
            refined += 1
            if refined >= REFINE_LINEAGES:
                break
        return proposals

    def explore(self, calendar: dict, timeframes, count: int, taken: set) -> list[Proposal]:
        key = f"explore:{slice_key(calendar)}"
        drawn = int(self.ledger.get_meta(key, "0"))
        proposals = []
        attempts = 0
        while len(proposals) < count and attempts < count * 20:
            rng = random.Random(f"explore|{self.seed}|{slice_key(calendar)}|{drawn}")
            drawn += 1
            attempts += 1
            candidate = explore_candidate(rng, calendar, timeframes)
            if candidate is None or candidate["candidate_hash"] in taken or self.ledger.known(candidate["candidate_hash"]):
                continue
            taken.add(candidate["candidate_hash"])
            proposals.append(Proposal(candidate, "explore"))
        self.ledger.set_state(key, str(drawn))
        return proposals

    # ----- scheduling ---------------------------------------------------

    def next_batch(self) -> list[Proposal]:
        taken: set = set()
        for _ in range(4):
            phase = self.phase
            if phase == PHASE_COVERAGE_M5:
                batch = self._coverage(("M5",), taken)
                if batch:
                    return batch
                self._set_phase(PHASE_REFINE_M5)
                self.ledger.set_state("m5_rounds", "0")
            elif phase == PHASE_REFINE_M5:
                batch = []
                for _ in range(len(self.slices)):
                    calendar = self.slices[self._cursor()]
                    batch.extend(self.refine(calendar, ("M5",), taken))
                    if self._advance():
                        rounds = int(self.ledger.get_meta("m5_rounds", "0")) + 1
                        self.ledger.set_state("m5_rounds", str(rounds))
                        if rounds >= M5_REFINE_ROUNDS:
                            self._set_phase(PHASE_COVERAGE_OTHER if self.other_timeframes else PHASE_OPEN)
                            break
                    if len(batch) >= BATCH_TARGET:
                        break
                if batch:
                    return batch
                if self.phase == PHASE_REFINE_M5:
                    # A whole pass found nothing left to refine on M5.
                    self._set_phase(PHASE_COVERAGE_OTHER if self.other_timeframes else PHASE_OPEN)
            elif phase == PHASE_COVERAGE_OTHER:
                batch = self._coverage(self.other_timeframes, taken)
                if batch:
                    return batch
                self._set_phase(PHASE_OPEN)
            else:
                batch = []
                for _ in range(len(self.slices)):
                    calendar = self.slices[self._cursor()]
                    refined = self.refine(calendar, self.timeframes, taken)
                    batch.extend(refined)
                    batch.extend(self.explore(calendar, self.timeframes, EXPLORE_PER_VISIT if refined else EXPLORE_WHEN_IDLE, taken))
                    self._advance()
                    if len(batch) >= BATCH_TARGET:
                        break
                return batch
        return []


_CONTEXT: DiscoveryContext | None = None


def _init_worker(parquet_root: str, timeframes: tuple) -> None:
    global _CONTEXT
    # The parent decides when to stop. A worker finishes the candidate it holds.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _CONTEXT = DiscoveryContext.from_snapshot(Path(parquet_root), timeframes=timeframes)


def _evaluate_in_worker(candidate: dict) -> dict:
    if _CONTEXT is None:
        raise RuntimeError("worker has no discovery context")
    return _CONTEXT.evaluate(candidate, keep_trades="positive")


def _write_artifact(root: Path, payload: dict, trades: list) -> str:
    """Trade list and metrics of a trial that became the best of its slice. Written once, never overwritten."""
    folder = root / payload["candidate_hash"][:16]
    folder.mkdir(parents=True, exist_ok=True)
    trades_path = folder / "trades.parquet"
    if not trades_path.exists():
        pd.DataFrame(trades).to_parquet(trades_path, index=False)
        (folder / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(folder)


def _describe(payload: dict) -> str:
    return (
        f"{payload['slice']} {payload['timeframe']} {payload['family']} {payload['params']} "
        f"stop={payload['stop_pips']}p rr={payload['reward_risk']} hold={payload['hold']}m dir={payload['direction']}"
    )


def run_continuous(
    snapshot: Path,
    *,
    resume: bool = True,
    minutes: float | None = None,
    workers: int | None = None,
    timeframes=RESEARCH_TIMEFRAMES,
    ledger_path: Path | None = None,
    max_trials: int | None = None,
) -> dict:
    """Run the discovery search until the deadline, the stop file, or Ctrl+C.

    Create `research/discovery/STOP` (next to the ledger) to stop after the
    batch in flight. Completed trials are already in the ledger.
    """
    from atlas.atlas_core.policy import discovery_financing
    from atlas.local_research.discovery import discovery_data_hash

    snapshot = Path(snapshot)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    ledger_path = Path(ledger_path) if ledger_path is not None else default_ledger_path()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_root = ledger_path.parent / ARTIFACT_DIR
    stop_file = ledger_path.parent / STOP_FILE
    timeframes = tuple(assert_research_timeframe(name) for name in timeframes)
    if not resume and ledger_path.exists():
        raise FileExistsError(f"{ledger_path} exists; ledgers are preserved, so pass resume or another ledger path")
    ledger = Ledger(
        ledger_path,
        evaluator_version=EVALUATOR_VERSION,
        config_hash=search_config_hash(),
        data_hash=discovery_data_hash(parquet_root),
        seed=SEED,
        objective=OBJECTIVE_ID,
        # The workers' contexts carry the financing schedule (spec V2.0.4); the ledger is pinned to the same cost model.
        cost_model=cost_model_id(DISCOVERY_CONFIG, discovery_financing()),
    )
    ledger.recover_stale(timedelta(seconds=0))
    plan = SearchPlan(ledger, timeframes=timeframes, seed=SEED)
    workers = workers or max(1, min(5, (os.cpu_count() or 2) // 2))
    deadline = None if minutes is None else time.monotonic() + float(minutes) * 60
    print(
        f"ledger {ledger_path} objective {OBJECTIVE_ID} cost_model {ledger.cost_model} "
        f"timeframes {','.join(timeframes)} workers {workers} phase {plan.phase}",
        flush=True,
    )
    done = 0
    scored = 0
    stopped = "deadline"
    started = time.monotonic()
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(parquet_root), timeframes))
    try:
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                break
            if stop_file.exists():
                stopped = "stop_file"
                break
            if max_trials is not None and done >= max_trials:
                stopped = "max_trials"
                break
            batch = plan.next_batch()
            if not batch:
                stopped = "nothing_left_to_propose"
                break
            if max_trials is not None:
                batch = batch[: max(0, max_trials - done)]
            futures = {}
            for proposal in batch:
                candidate = proposal.candidate
                ledger.start(
                    candidate["candidate_hash"],
                    candidate["family"],
                    candidate["params"],
                    proposal.parent_hash,
                    "general" if candidate["slice"] == "general" else "specialist",
                    SEED,
                    slice_key=candidate["slice"],
                    timeframe=candidate["timeframe"],
                    origin=proposal.origin,
                )
                futures[pool.submit(_evaluate_in_worker, candidate)] = proposal
            batch_scored = 0
            for future in as_completed(futures):
                proposal = futures[future]
                digest = proposal.candidate["candidate_hash"]
                try:
                    payload = future.result()
                except BrokenProcessPool as exc:
                    # Not the candidate's fault. Its row stays RUNNING and is retried on the next start.
                    raise RuntimeError("a search worker died; the run was stopped and nothing was scored for the batch in flight") from exc
                except Exception as exc:
                    ledger.fail(digest, f"{exc.__class__.__name__}: {exc}"[:500])
                    print(f"FAILED {digest[:12]} {exc.__class__.__name__}: {exc}", flush=True)
                    done += 1
                    continue
                trades = payload.pop("trades", None)
                payload["origin"] = proposal.origin
                payload["parent"] = proposal.parent_hash
                payload["parent_score"] = proposal.parent_score
                moved = ledger.record_scored(payload)
                payload["adopted"] = bool(moved["lineage"])
                payload["moved"] = moved
                # Trades are kept for a model that became the best of its slice. Any other
                # trial can be replayed from its definition with `atlas report candidate`.
                keep = trades and (moved["slice"] or moved["slice_qualified"])
                payload["artifact"] = _write_artifact(artifact_root, payload, trades) if keep else None
                ledger.complete(digest, payload, payload["runtime_sec"])
                done += 1
                if payload["score"] is not None:
                    scored += 1
                    batch_scored += 1
                if moved["slice"]:
                    print(f"BEST {payload['score']:+.5f} {payload['status']} {_describe(payload)}", flush=True)
                if moved["slice_qualified"]:
                    flag = " MEETS 0.01" if payload["meets_target"] else ""
                    print(f"QUALIFIED {payload['score']:+.5f}{flag} dd={payload['max_drawdown']:.4f} {_describe(payload)}", flush=True)
            elapsed = time.monotonic() - started
            print(
                f"[{plan.phase}] batch {len(batch)} scored {batch_scored} | total {done} scored {scored} "
                f"| {done / max(elapsed, 1e-9):.1f} trials/s | {datetime.now(timezone.utc).strftime('%H:%M:%S')}Z",
                flush=True,
            )
    except KeyboardInterrupt:
        stopped = "interrupted"
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        counts = ledger.counts()
        ledger.close()
    summary = {"stopped": stopped, "trials_this_run": done, "scored_this_run": scored, "ledger": str(ledger_path), "counts": counts}
    print(json.dumps(summary), flush=True)
    return summary
