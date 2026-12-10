"""Experiment accounting (ATLAS_MASTER_SPEC.md V2.0.7).

N is the number the luck hurdle sqrt(2 ln N) is computed from. It counts every
data-dependent look at the research years, in one directory:

- `screen_log.jsonl`: every variant the idea screen has judged, once per cost
  model it was judged under. Lines written before V2.0 carry no cost model;
  all of them were judged under the financing proxy of V1.1 to V1.5.
- `experiments.jsonl`: every preliminary experiment. A test of whether a
  relationship exists, a feature kept or dropped because of what the data
  showed, a model architecture or hyperparameter setting that was fitted and
  compared, a threshold or horizon chosen by looking, a mathematical
  expression that was evaluated. One line each, whatever its result.

Both files are append-only. Nothing is removed, a failed experiment counts
exactly like a successful one, and N never falls. Recording the same
definition twice adds nothing: it is the same look.

What N does not do is stated in the spec: the hurdle treats the tries as
independent and of equal weight, and adaptive research is neither. It is a
floor on scepticism, not a guarantee.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from atlas.hashing import content_hash

UTC = timezone.utc
SCREEN_LOG = "screen_log.jsonl"
EXPERIMENT_LOG = "experiments.jsonl"
# The cost model of every screen-log line written before V2.0: spread, 0.1 pip slippage and the 6% / 2% financing proxy.
LEGACY_COST_MODEL = "e4de7bde797ec698"
# What a preliminary experiment can be. A new kind needs a spec version, so that nothing is filed under a name that hides it.
KINDS = (
    "relationship_test",    # does a measured relationship exist: a correlation, a lead-lag, a conditional return, an entropy
    "expression",           # a mathematical expression evaluated as a signal or a feature
    "feature_selection",    # a feature or a set of features kept or dropped because of a result on data
    "model_selection",      # a model architecture fitted and compared
    "hyperparameter",       # a hyperparameter setting fitted and compared
    "threshold",            # an entry, exit, probability or abstention threshold chosen by a result on data
    "horizon",              # a holding period or prediction horizon chosen by a result on data
    "allocation",           # research effort moved because of results (recorded with the results it was moved on)
    # V2.0.24
    "baseline",             # randomized entries matched to a screened variant, simulated with its exit
    "cost_attribution",     # a screened variant simulated again at the mid price with no costs, or at stressed costs
)


class AccountingError(ValueError):
    """An experiment was not described well enough to be counted."""


def _lines(path: Path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def screened_keys(screen_log: Path) -> set:
    """(variant id, cost model) of everything the screen has judged."""
    return {(line["candidate_hash"], line.get("cost_model") or LEGACY_COST_MODEL) for line in _lines(screen_log)}


def experiment_ids(experiment_log: Path) -> set:
    return {line["experiment_id"] for line in _lines(experiment_log)}


def research_count(directory: Path) -> int:
    """N: screened (variant, cost model) pairs plus recorded preliminary experiments in `directory`."""
    directory = Path(directory)
    return len(screened_keys(directory / SCREEN_LOG)) + len(experiment_ids(directory / EXPERIMENT_LOG))


def experiment_id(kind: str, definition: dict) -> str:
    """Identity of an experiment: what kind of look it was and exactly what was looked at."""
    if kind not in KINDS:
        raise AccountingError(f"unknown experiment kind {kind!r}; known: {', '.join(KINDS)}")
    if not isinstance(definition, dict) or not definition:
        raise AccountingError("an experiment needs a definition: what was computed, on which pair, timeframe and years")
    return content_hash({"kind": kind, "definition": definition})[:32]


def record_experiment(directory: Path, kind: str, definition: dict, *, engine: str, hypothesis: str | None = None, result: dict | None = None) -> tuple:
    """Count one preliminary experiment. Returns (experiment id, True if it was new).

    Call it when the experiment is run, before its result is read by whatever
    decides what to do next, and call it for every experiment, not only the
    ones worth keeping. `result` is stored for the research memory; it does not
    change the identity, so a repeated run of the same definition is not
    counted twice.
    """
    if not engine:
        raise AccountingError("an experiment names the engine that ran it")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / EXPERIMENT_LOG
    key = experiment_id(kind, definition)
    if key in experiment_ids(path):
        return key, False
    record = {"utc": datetime.now(UTC).isoformat(), "experiment_id": key, "kind": kind, "engine": engine, "hypothesis": hypothesis, "definition": definition, "result": result}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")
    return key, True
