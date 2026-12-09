"""One validation of trained models that did not qualify (ATLAS_MASTER_SPEC.md V2.0.23).

The owner asked, once, for the four models of the December 2026 training run
that were positive after costs on 2011-2023 to be traded on 2024 onward. None
of them passed the promotion rule, so none had become a strategy; this module
is the exception the owner approved, and it is not run again.

For each model:

- its definition is read from the bundle, unchanged: features, label, the
  settings it compares and how one is chosen;
- it is refit once in one more walk-forward step, trained on rows resolved by
  31 December 2023 with its setting chosen on the last twelve months of that,
  as in every research step, and it predicts the validation window;
- its prediction becomes a strategy by the engine's own rule for a model
  (`engine.strategy_variants`, the wide stop at 3:1, signal at one typical
  size), and `ValidationScorer` runs that through the simulator, stores the
  result and logs it.

The predictions are kept under `research/validation/`, never in research
memory. Nothing here is read by the search.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from atlas.atlas_core.accounting import record_experiment
from atlas.local_research.discovery import attach_cross_market
from atlas.local_research.evaluate import make_candidate
from atlas.validation.scoring import ACCESS_LOG, DEFAULT_DIR, ValidationScorer, load_validation_tape, log_access, validation_fold, validation_window_end

UTC = timezone.utc
# The four models, fixed before this module was written: (family, objective, timeframe, hold in minutes), all features.
MODELS = (("tcn", "direction", "D", 14400), ("gru", "direction", "D", 7200), ("mlp", "move", "D", 14400), ("gru", "move", "D", 7200))
PREDICTIONS = "model_predictions"
RESULT = "model_check_v2_0_23.json"


def bundle_definition(bundle: Path, family: str, objective: str, timeframe: str, hold: int) -> dict:
    """The definition of one trained model of a bundle, as it was trained."""
    manifest = json.loads((Path(bundle) / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["models"]:
        record = json.loads((Path(bundle) / entry["record"]).read_text(encoding="utf-8")) if isinstance(entry["record"], str) else entry["record"]
        found = record["definition"]
        if (found.get("model"), found.get("objective"), found.get("timeframe"), int(found.get("hold", -1)), found.get("feature_set")) == (family, objective, timeframe, int(hold), "all"):
            return found
    raise KeyError(f"no {family} {objective} {timeframe} {hold} model in {bundle}")


def refit_definition(definition: dict, fold) -> dict:
    """The model refit for the validation window. A new definition, so it never shares an id with the research model."""
    return {**definition, "kind": "validation_refit", "refit_of": dict(definition),
            "periods": [[fold.fold_id, fold.train_end.isoformat(), fold.test_start.isoformat(), fold.test_end.isoformat()]]}


def run(parquet_root: Path, bundle: Path, *, out_dir: Path = DEFAULT_DIR, screen_dir: Path | None = None, device: str = "auto", say=print) -> dict:
    from atlas.local_research.screen import DEFAULT_DIR as SCREEN_DIR
    from atlas.research_engine import families, learning, trainer
    from atlas.research_engine.engine import STOPS_BY_HOLD

    out_dir = Path(out_dir)
    if (out_dir / RESULT).exists():
        raise RuntimeError(f"{out_dir / RESULT} exists: this check was run once and is not run again")
    log = out_dir / ACCESS_LOG
    root = Path(parquet_root)
    screen_dir = Path(SCREEN_DIR if screen_dir is None else screen_dir)
    device = families.resolve_device(device)
    log_access(log, {"event": "model_check_start", "spec": "V2.0.23", "models": [list(model) for model in MODELS], "bundle": Path(bundle).name})

    frames = {}
    for timeframe in sorted({model[2] for model in MODELS}):
        first = None if timeframe == "D" else learning.TRAIN_START_YEAR - 2
        frames[timeframe] = attach_cross_market(load_validation_tape(root, "EUR_USD", timeframe, start_year=first, log_path=log),
                                                load_validation_tape(root, "GBP_USD", timeframe, start_year=first, log_path=log),
                                                load_validation_tape(root, "EUR_GBP", timeframe, start_year=first, log_path=log))
    m5 = load_validation_tape(root, "EUR_USD", "M5", start_year=learning.TRAIN_START_YEAR - 1, log_path=log)
    fold = validation_fold(validation_window_end(m5))
    history = trainer.History.from_frames(frames, m5)
    store = learning.use_store(out_dir / PREDICTIONS)
    train_start = datetime(learning.TRAIN_START_YEAR, 1, 1, tzinfo=UTC)

    refits = []
    for family, objective, timeframe, hold in MODELS:
        definition = bundle_definition(bundle, family, objective, timeframe, hold)
        table, labels = history.table(timeframe), history.labels(timeframe, hold, objective)
        matrix = table["matrix"][:, [learning.FEATURE_SET.index(text) for text in definition["features"]]]
        step = trainer.prepare_step(matrix, labels, table["decision_ns"], objective, fold, train_start)
        done = trainer.train_step(family, definition["search"]["settings"], step, objective, labels["target"], device=device)
        scaled = np.full(len(matrix), np.nan)
        scaled[step["predict"]] = done["z_predict"]
        refit = refit_definition(definition, fold)
        key = store.save(refit, table["close_time"], scaled)
        # The setting was chosen on 2023 rows, so the choice is counted with the research years.
        record_experiment(screen_dir, "model_selection", refit, engine="validation", result={"chosen": done["chosen"], "fit_rows": done["fit_rows"], "stop_rows": done["stop_rows"]})
        refits.append({"family": family, "objective": objective, "timeframe": timeframe, "hold": hold, "model_id": key, "chosen_setting": done["chosen"],
                       "fit_rows": done["fit_rows"], "stop_rows": done["stop_rows"], "predicted_rows": done["predicted_rows"],
                       "prediction_against_outcome_2024_on": done["information"], "device": device})
        say(f"refit {family} {objective} {timeframe} {hold}m: setting {done['chosen']}, {done['predicted_rows']} bars predicted")

    scorer = ValidationScorer.from_snapshot(root, sorted(frames), out_dir=out_dir)
    results = []
    for refit in refits:
        wide, _ = STOPS_BY_HOLD[int(refit["hold"])]
        candidate = make_candidate("pred", refit["timeframe"], {"id": refit["model_id"], "k": 10, "follow": 1}, None, stop_pips=wide, reward_risk="3.0", hold=int(refit["hold"]))
        scored = scorer.score(candidate)
        results.append({**refit, "candidate_hash": candidate["candidate_hash"], "stop_pips": wide, "reward_risk": "3.0", "validation": scored})
        say(f"{refit['family']} {refit['objective']} {refit['timeframe']} {refit['hold']}m: {scored['status']}, {scored['closed_trades']} trades")

    body = {"spec": "V2.0.23", "utc": datetime.now(UTC).isoformat(), "bundle": Path(bundle).name, "window": [fold.test_start.isoformat(), fold.test_end.isoformat()],
            "validated_so_far": scorer.validated(), "models": results}
    (out_dir / RESULT).write_text(json.dumps(body, indent=1, default=str), encoding="utf-8")
    log_access(log, {"event": "model_check_done", "spec": "V2.0.23", "validated_so_far": scorer.validated()})
    return body
