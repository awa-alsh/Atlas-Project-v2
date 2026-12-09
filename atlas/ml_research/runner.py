"""Discovery-only ML baselines. Separate from the local ledger. No M1 training and no 2024 data.

One model is one candidate. It is trained three times, once per walk-forward
fold, each time only on rows decided and fully resolved before that fold's
train end, and its orders are simulated on that fold's test window by the
shared simulator. The three test windows give one discovery score through
`assess_folds`, the same score and the same gates as the local search.

The label and the order share one execution template (stop, target, hold). The
label is the outcome of that exact exit, computed with the simulator's own fill
and exit rules. The orders are checked against the label definition before they
are simulated.

Results are JSON files under the output directory. This engine never opens the
local SQLite ledger.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from atlas.atlas_core.interfaces import OrderIntent
from atlas.atlas_core.labels import LabelSpec, assert_orders_match_labels, template_outcomes, training_mask
from atlas.atlas_core.metrics import OBJECTIVE_ID, FoldMetrics, assess_folds, eligible_months, fold_metrics_from_result
from atlas.atlas_core.policy import DISCOVERY_CONFIG, cost_model_id
from atlas.atlas_core.rewards import template_for_model
from atlas.atlas_core.splits import DEFAULT_FOLDS
from atlas.atlas_core.stops import verify_stops
from atlas.atlas_core.timealign import from_ns, ns
from atlas.atlas_core.version import DISCOVERY_SCORE_WARNING, EVALUATOR_VERSION, NO_QUALIFIED_MODEL
from atlas.execution import prepare_tape, simulate
from atlas.ml_research.experiment import apply_threshold, calibrate_side_threshold, load_checkpoint, save_checkpoint
from atlas.ml_research.models.linear import RidgeModel
from atlas.ml_research.models.trees import CatBoostModel, LightGBMModel, XGBoostModel
from atlas.validation.selector import select_candidate

MODEL_NAMES = ("ridge", "lightgbm", "xgboost", "catboost")
MIN_TRAIN_ROWS = 50
MIN_TEST_ROWS = 10
TIMEFRAME = "M5"


def _fit_model(name: str, x, y):
    if name == "ridge":
        return RidgeModel(lam=1.0).fit(x, y)
    if name == "lightgbm":
        return LightGBMModel(seed=17, n_estimators=40).fit(x, y)
    if name == "xgboost":
        return XGBoostModel(seed=17, n_estimators=40).fit(x, y)
    if name == "catboost":
        return CatBoostModel(seed=17, iterations=40).fit(x, y)
    raise KeyError(name)


def executable_returns(frame, stop: float | str = "0.0010", target: float | str = "0.0015", hold_minutes: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Long and short outcome of an order decided at each bar close, in multiples of the stop.

    Thin wrapper over `template_outcomes`: the next bar's open, the same stop,
    target, slippage and time exit as the simulator.
    """
    spec = LabelSpec(Decimal(str(stop)), Decimal(str(target)), int(hold_minutes), DISCOVERY_CONFIG.slippage_pips)
    outcome = template_outcomes(frame, spec)
    return outcome["long_r"], outcome["short_r"]


def feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    close = frame["bid_c"].to_numpy(dtype=float)
    ret1 = np.full(len(close), np.nan)
    ret12 = np.full(len(close), np.nan)
    ret1[1:] = np.log(close[1:] / close[:-1])
    ret12[12:] = np.log(close[12:] / close[:-12])
    spread = (frame["ask_c"] - frame["bid_c"]).to_numpy(dtype=float)
    stamps = pd.to_datetime(frame["close_time"], utc=True)
    return np.column_stack(
        [ret1, ret12, spread, stamps.dt.hour.to_numpy(), stamps.dt.day_of_week.to_numpy(), stamps.dt.month.to_numpy()]
    )


def model_orders(directions, decision_times, template: dict, *, strategy_id: str, model_name: str) -> list[OrderIntent]:
    """Orders for a model's signals. Stop, target and hold all come from `template`."""
    hold = timedelta(minutes=int(template["hold_minutes"]))
    stop = Decimal(template["stop"])
    target = Decimal(template["target"])
    intents = []
    ready = None
    for when, side in zip(decision_times, directions):
        if int(side) == 0 or (ready is not None and when < ready):
            continue
        intents.append(OrderIntent(when, "EUR_USD", int(side), stop, target, hold, strategy_id, model_name, TIMEFRAME))
        ready = when + hold
    return intents


def _state_path(out_dir: Path) -> Path:
    return out_dir / "state.json"


def _identity(financing=None) -> dict:
    return {"evaluator": EVALUATOR_VERSION, "objective": OBJECTIVE_ID, "cost_model": cost_model_id(DISCOVERY_CONFIG, financing)}


def _load_state(out_dir: Path, resume: bool, financing=None) -> dict:
    """Completed fold results of this evaluator. A checkpoint from other rules is set aside, not mixed in and not deleted."""
    path = _state_path(out_dir)
    if not path.exists():
        return {}
    try:
        state = load_checkpoint(path)
    except (ValueError, FileNotFoundError):
        state = None
    same_rules = isinstance(state, dict) and isinstance(state.get("completed"), dict) and all(state.get(key) == value for key, value in _identity(financing).items())
    if same_rules and resume:
        return state["completed"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    kept = path.with_name(f"state.before_{EVALUATOR_VERSION}_{stamp}.json")
    path.replace(kept)
    side = path.with_suffix(path.suffix + ".sha256")
    if side.exists():
        side.replace(kept.with_suffix(kept.suffix + ".sha256"))
    print(f"earlier ML checkpoint kept as {kept.name}; starting this evaluator's results fresh", flush=True)
    return {}


def _remember(out_dir: Path, done: dict, financing=None) -> None:
    save_checkpoint(_state_path(out_dir), {"completed": done, **_identity(financing)})


def _fold_from_row(row: dict) -> FoldMetrics:
    if not row.get("applicable", True):
        return FoldMetrics(row["fold"], False, None, 0.0, 0)
    return FoldMetrics(
        fold_id=row["fold"],
        applicable=True,
        geometric_monthly=None,
        max_drawdown=float(row["max_drawdown"]),
        closed_trades=int(row["trades"]),
        years=set(row["years"]),
        ruin=bool(row["ruin"]),
        eligible_returns=list(row["monthly_returns"]),
        trades_by_year={int(year): int(count) for year, count in row["trades_by_year"].items()},
    )


def run_ml_from_tape(tape: pd.DataFrame, out_dir: Path, *, minutes: int, resume: bool, m1=None, financing=None) -> dict:
    """Train and score every model on `tape`. `m1` is the EUR_USD M1 stop index, when it is available.

    Without M1 the stop check cannot run, so no model can be reported as
    qualified; its score is still recorded for a later local re-evaluation.
    `financing` is the schedule of spec V2.0.4 that the test windows are charged
    under; `run_ml` always passes it. Labels do not include financing.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if tape["close_time"].max() >= pd.Timestamp("2024-01-01", tz="UTC"):
        raise ValueError("ML discovery refused a tape that reaches 2024")
    tape = tape.sort_values("open_time").reset_index(drop=True)
    features = feature_matrix(tape)
    finite_features = np.isfinite(features).all(axis=1)
    whole_tape = prepare_tape(tape)
    decision_ns = whole_tape.close_ns
    labels: dict[str, dict] = {}
    fold_tapes: dict[str, object] = {}
    done = _load_state(out_dir, resume, financing)
    deadline = time.monotonic() + max(minutes, 1) * 60
    config = DISCOVERY_CONFIG
    evaluated = 0
    models = []
    for model_name in MODEL_NAMES:
        template = template_for_model(model_name)
        spec = LabelSpec.from_template(template, config.slippage_pips)
        if template["id"] not in labels:
            labels[template["id"]] = template_outcomes(whole_tape, spec)
        outcome = labels[template["id"]]
        # The training target is the edge of long over short under this exact exit.
        edge = outcome["long_r"] - outcome["short_r"]
        rows = []
        for fold in DEFAULT_FOLDS:
            trial_id = f"{model_name}:{template['id']}:{fold.fold_id}"
            if trial_id in done:
                rows.append(done[trial_id])
                continue
            if time.monotonic() >= deadline:
                break
            train = training_mask(decision_ns, outcome["label_end_ns"], fold.train_end) & finite_features & np.isfinite(edge)
            # Test rows need features only. Their labels are never read.
            test = (decision_ns >= ns(fold.test_start)) & (decision_ns <= ns(fold.test_end)) & finite_features
            if int(train.sum()) < MIN_TRAIN_ROWS or int(test.sum()) < MIN_TEST_ROWS:
                row = {"trial_id": trial_id, "model": model_name, "fold": fold.fold_id, "applicable": False, "reason": "not_enough_rows"}
                done[trial_id] = row
                rows.append(row)
                _remember(out_dir, done, financing)
                continue
            model = _fit_model(model_name, features[train], edge[train])
            threshold = calibrate_side_threshold(model.predict(features[train]), outcome["long_r"][train], outcome["short_r"][train])
            direction = apply_threshold(model.predict(features[test]), threshold)
            test_times = [from_ns(value) for value in decision_ns[test].tolist()]
            intents = model_orders(direction, test_times, template, strategy_id=f"{model_name}:{template['id']}", model_name=model_name)
            assert_orders_match_labels(spec, intents)
            if fold.fold_id not in fold_tapes:
                from atlas.local_research.discovery import _slice_fold

                fold_tapes[fold.fold_id] = prepare_tape(_slice_fold(tape, fold.test_start, fold.test_end), financing)
            result = simulate(fold_tapes[fold.fold_id], intents, config, engine="numba")
            metrics = fold_metrics_from_result(fold.fold_id, result, eligible_months(None, fold.test_start, fold.test_end))
            check = None if m1 is None else verify_stops(result.trades, *m1)
            row = {
                "trial_id": trial_id,
                "model": model_name,
                "fold": fold.fold_id,
                "applicable": True,
                "reward_risk": template["reward_risk"],
                "stop": template["stop"],
                "target": template["target"],
                "hold_minutes": template["hold_minutes"],
                "threshold": threshold,
                "train_rows": int(train.sum()),
                "test_rows": int(test.sum()),
                "trades": metrics.closed_trades,
                "geometric_monthly": metrics.geometric_monthly,
                "max_drawdown": metrics.max_drawdown,
                "years": sorted(metrics.years),
                "trades_by_year": {str(year): count for year, count in metrics.trades_by_year.items()},
                "ruin": metrics.ruin,
                "monthly_returns": metrics.eligible_returns,
                "financing": metrics.raw["financing"],
                "m1": None if check is None else check.as_dict(),
            }
            done[trial_id] = row
            rows.append(row)
            evaluated += 1
            _remember(out_dir, done, financing)
            print(f"{trial_id} trades={metrics.closed_trades} geo={metrics.geometric_monthly} dd={metrics.max_drawdown:.4f}", flush=True)
        if len(rows) < len(DEFAULT_FOLDS):
            continue
        applicable = [row for row in rows if row.get("applicable", True)]
        checks = [row["m1"] for row in applicable]
        m1_unresolved = None if not applicable or any(item is None for item in checks) else sum(item["unresolved"] for item in checks)
        verdict = assess_folds([_fold_from_row(row) for row in rows], m1_unresolved=m1_unresolved)
        models.append(
            {
                "strategy_id": f"{model_name}:{template['id']}",
                "model": model_name,
                "timeframe": TIMEFRAME,
                "reward_risk": template["reward_risk"],
                "stop": template["stop"],
                "target": template["target"],
                "hold_minutes": template["hold_minutes"],
                "status": verdict.status,
                "qualified": verdict.qualified,
                "score": verdict.score,
                "selection_score": verdict.selection_score,
                "meets_target": verdict.meets_target,
                "reasons": verdict.reasons,
                "max_drawdown": max((row["max_drawdown"] for row in applicable), default=0.0),
                "closed_trades": sum(row["trades"] for row in applicable),
                "eligible_months": verdict.eligible_months,
                "m1_unresolved": m1_unresolved,
                "folds": [row["fold"] for row in applicable],
            }
        )
    choice = select_candidate(models)
    report = {
        **_identity(financing),
        "warning": DISCOVERY_SCORE_WARNING,
        "hypotheses": evaluated,
        "selection": NO_QUALIFIED_MODEL if choice.strategy_id is None else choice.strategy_id,
        "models": models,
        "trials": list(done.values()),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_ml(snapshot: Path, *, minutes: int, resume: bool, out_dir: Path | None = None) -> dict:
    from atlas.local_research.discovery import load_discovery_tape, load_m1_stop_index

    snapshot = Path(snapshot)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    tape = load_discovery_tape(parquet_root, "EUR_USD", TIMEFRAME)
    try:
        # Stop verification only. The Colab snapshot has no M1, so there the check cannot run.
        m1 = load_m1_stop_index(parquet_root, start_year=DEFAULT_FOLDS[0].test_start.year - 1)
    except FileNotFoundError:
        m1 = None
        print("EUR_USD M1 is not in this snapshot: the stop check cannot run here, so no model can be marked qualified", flush=True)
    from atlas.atlas_core.policy import discovery_financing

    return run_ml_from_tape(tape, Path(out_dir) if out_dir is not None else Path("research") / "ml", minutes=minutes, resume=resume, m1=m1, financing=discovery_financing())
