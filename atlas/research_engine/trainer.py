"""The training run of the machine learning engine (spec V2.0.11, built as V2.0.18).

`atlas research learn` runs wherever the pre-2024 candles are: on a Colab
graphics card or on this computer. It trains, for every timeframe and hold of
a written plan and every objective, each model family of `families.py`, and
writes what it found to a folder, the bundle. It opens no ledger, no research
memory, no M1 candle and nothing from 2024 on, and it computes no profit.

What one model is:

- an objective: the size of the move over the hold (`move`), whether it is up
  (`direction`), or the buy result less the sell result of one fixed exit by
  the simulator's own fill rules (`outcome`);
- a family and the settings it may be tried with (`families.settings`);
- walk-forward steps, one for each screen period. In a step every setting is
  fitted on the fit rows of the training window and compared on its last
  twelve months, the validation rows. The setting with the lowest loss there
  predicts the period. The period itself takes no part in the choice;
- a score: that prediction less its mean, divided by its standard deviation,
  both measured on the validation rows. A model that predicts the same thing
  for every bar therefore gives no signal.

The label and the features are held inside the 1st and 99th percentile of the
training rows of each step, as in V2.0.17.

Nothing here is counted, because nothing here can see the count. Every
setting tried and every model is listed in the bundle, and the research
engine counts each of them when it takes the bundle in (`engine.adopt`): a
setting as a `hyperparameter` experiment, a model as a `model_selection`
experiment, the test of its signal as a `relationship_test`. A bundle that
was run is to be taken in, whatever it found.

Where the financing schedule is present the run also shows, for each model,
the relationship test the engine will make. That is a preview. The engine
computes it again and that is the one recorded.
"""

from __future__ import annotations

import json
import os
import platform
import time
import traceback
import warnings
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from atlas.atlas_core.timealign import ns
from atlas.atlas_core.version import EVALUATOR_VERSION, SPEC_VERSION
from atlas.hashing import sha256_bytes
from atlas.research_engine import families, learning
from atlas.research_engine import hypotheses as sources
from atlas.research_engine.learning import FEATURE_SET, LIMIT_PERCENT, TRAIN_START_YEAR
from atlas.research_engine.relationships import build_move_tape, relationship_test, verdict

UTC = timezone.utc
DEFAULT_DIR = Path("research") / "ml_engine"
BUNDLE_FORMAT = "atlas_ml_bundle_v1"
MANIFEST = "manifest.json"
SUMMARY = "SUMMARY.md"
STOP_FILE = "STOP"
OBJECTIVES = ("move", "direction", "outcome")
FEATURE_SETS = ("all", "own")
# How many settings of a family are compared: (linear, trees, networks). Every one of them is counted when the bundle is taken in.
SEARCH_SIZES = {"small": (2, 3, 2), "standard": (3, 6, 4), "large": (5, 12, 8)}
MIN_FIT_ROWS = 1000
MIN_STOP_ROWS = 200
# How often the process may end while one model is being trained before a run leaves that model out. A disconnect is one such end;
# a library that crashes the interpreter is another, and without this a run would die at the same model every time it was started.
MAX_DEATHS = 2
SELECTION_RULE = "the setting with the lowest loss on the validation rows of each step; the period predicted takes no part"
SCORE_RULE = "the chosen setting's prediction less its mean, divided by its standard deviation, both on the validation rows of the step"
ENSEMBLE_RULE = "the mean of the members' scores, divided by the standard deviation of that mean on the validation rows of the step"
# A feature that reads another pair. Leaving these out is the ablation of the support pairs (spec V2.0.11).
_CROSS = ("gret(", "xret(", "tri(")
# The files whose contents decide what a bundle's numbers mean. Their hash travels with the bundle.
_CODE = ("research_engine/families.py", "research_engine/trainer.py", "research_engine/learning.py", "research_engine/expressions.py",
         "research_engine/relationships.py", "ml_research/predictor.py", "atlas_core/labels.py")


# ----- what a model is ------------------------------------------------------------


def feature_names(feature_set: str) -> list:
    if feature_set == "all":
        return list(FEATURE_SET)
    if feature_set == "own":
        return [text for text in FEATURE_SET if not any(mark in text for mark in _CROSS)]
    raise ValueError(f"a feature set is one of {FEATURE_SETS}")


def outcome_exit(hold: int) -> dict:
    """The exit an `outcome` label describes: the wide-stop strategy the engine builds on a promoted relationship of this hold."""
    from atlas.research_engine.engine import STOPS_BY_HOLD

    return {"stop_pips": int(STOPS_BY_HOLD[int(hold)][0]), "reward_risk": "3.0", "hold": int(hold)}


def label_text(objective: str, hold: int) -> str:
    if objective == "move":
        return "mid move over the hold / atr(14)"
    if objective == "direction":
        return "whether the mid move over the hold is up"
    if objective == "outcome":
        exit_ = outcome_exit(hold)
        return f"buy result less sell result in multiples of the stop: stop {exit_['stop_pips']} pips, target {exit_['reward_risk']} stops, hold {exit_['hold']} minutes, by the simulator's exits"
    raise ValueError(f"an objective is one of {OBJECTIVES}")


def _periods(folds) -> list:
    return [[fold.fold_id, fold.train_end.isoformat(), fold.test_start.isoformat(), fold.test_end.isoformat()] for fold in folds]


def _common(family: str, objective: str, timeframe: str, hold: int, folds, feature_set: str) -> dict:
    from atlas.ml_research.predictor import EARLY_STOP_MONTHS

    if timeframe not in sources.HOLDS or int(hold) not in sources.HOLDS[timeframe]:
        raise ValueError(f"a {timeframe} model is trained for a hold of {sources.HOLDS.get(timeframe)} minutes")
    return {
        "model": family, "objective": objective, "pair": "EUR_USD", "timeframe": timeframe, "hold": int(hold), "label": label_text(objective, hold),
        "features": feature_names(feature_set), "feature_set": feature_set, "train_start_year": TRAIN_START_YEAR, "validation_months": EARLY_STOP_MONTHS,
        "limits": {"percent": LIMIT_PERCENT, "of": "the training rows of each step", "applied_to": ["features"] if objective == "direction" else ["label", "features"]},
        "training": families.training_rule(family), "seed": families.SEED, "periods": _periods(folds),
    }


def setting_definition(family: str, objective: str, timeframe: str, hold: int, folds, feature_set: str, setting: dict) -> dict:
    """One setting of one family on one question. The experiment that fitting and comparing it is."""
    return {"kind": "model_setting", **_common(family, objective, timeframe, hold, folds, feature_set), "setting": dict(setting)}


def model_definition(family: str, objective: str, timeframe: str, hold: int, folds, feature_set: str, count: int) -> dict:
    """Exactly what a searched model is, known before it is trained: the question, the family, the settings compared and how one is chosen."""
    return {"kind": "searched_walk_forward_model", **_common(family, objective, timeframe, hold, folds, feature_set),
            "search": {"settings": families.settings(family, count)}, "selection": SELECTION_RULE, "score": SCORE_RULE}


def ensemble_definition(objective: str, timeframe: str, hold: int, folds, feature_set: str, members: list) -> dict:
    return {"kind": "model_ensemble", "model": "ensemble", "objective": objective, "pair": "EUR_USD", "timeframe": timeframe, "hold": int(hold),
            "label": label_text(objective, hold), "feature_set": feature_set, "members": sorted(int(member) for member in members), "weights": "equal",
            "score": ENSEMBLE_RULE, "periods": _periods(folds)}


def search_count(family: str, search: str) -> int:
    linear, trees, nets = SEARCH_SIZES[search]
    return {"linear": linear, "trees": trees, "nets": nets}[families.group(family)]


def code_hash() -> str:
    """Hash of the source files that decide what a bundle's numbers mean, with line endings made the same everywhere."""
    root = Path(__file__).resolve().parents[1]
    parts = []
    for name in _CODE:
        parts.append(name.encode("utf-8") + b"\n" + (root / name).read_bytes().replace(b"\r\n", b"\n"))
    return sha256_bytes(b"\n".join(parts))


# ----- the candles of a run -------------------------------------------------------


class History:
    """Pre-2024 candles, the features and the labels made from them, each made once."""

    def __init__(self, frame_of, m5_of, cost_tape_of=None):
        self._frame_of, self._m5_of, self._cost_tape_of = frame_of, m5_of, cost_tape_of
        self._tables: dict = {}
        self._labels: dict = {}
        self._m5 = None
        self._label_tape = None
        self._execution = None
        self._cost_tape = None
        self._cost_tried = False

    @classmethod
    def from_snapshot(cls, parquet_root: Path, *, with_costs: bool = True) -> "History":
        """The discovery loader's candles: year folders up to 2023 and no M1. The other two pairs are attached as inputs."""
        from atlas.local_research.discovery import attach_cross_market, load_discovery_tape
        from atlas.local_research.screen import SCREEN_FOLDS

        root = Path(parquet_root)

        def frame_of(timeframe: str) -> pd.DataFrame:
            first = None if timeframe == "D" else TRAIN_START_YEAR - 2
            return attach_cross_market(load_discovery_tape(root, "EUR_USD", timeframe, start_year=first), load_discovery_tape(root, "GBP_USD", timeframe, start_year=first),
                                       load_discovery_tape(root, "EUR_GBP", timeframe, start_year=first))

        def m5_of() -> pd.DataFrame:
            return load_discovery_tape(root, "EUR_USD", "M5", start_year=TRAIN_START_YEAR - 1)

        def cost_tape_of(m5: pd.DataFrame):
            from atlas.atlas_core.policy import discovery_financing

            first = pd.Timestamp(datetime(SCREEN_FOLDS[0].test_start.year - 1, 1, 1, tzinfo=UTC))
            return build_move_tape(m5[pd.to_datetime(m5["open_time"], utc=True) >= first].reset_index(drop=True), discovery_financing())

        return cls(frame_of, m5_of, cost_tape_of if with_costs else None)

    @classmethod
    def from_frames(cls, frames: dict, m5: pd.DataFrame, cost_tape=None) -> "History":
        """For tests: bars by timeframe and the M5 tape, already loaded."""
        return cls(lambda timeframe: frames[timeframe], lambda: m5, None if cost_tape is None else (lambda _m5: cost_tape))

    @property
    def m5(self) -> pd.DataFrame:
        if self._m5 is None:
            self._m5 = self._m5_of()
        return self._m5

    @property
    def label_tape(self):
        """Mid prices at M5 opens. No financing: a label is a move, not a result."""
        if self._label_tape is None:
            self._label_tape = build_move_tape(self.m5, None)
        return self._label_tape

    @property
    def cost_tape(self):
        """The tape the preview of a relationship test is made on, or None when the financing schedule is not here."""
        if not self._cost_tried:
            self._cost_tried = True
            if self._cost_tape_of is not None:
                try:
                    self._cost_tape = self._cost_tape_of(self.m5)
                except Exception as exc:  # no schedule beside the package: the preview is left out, the training is not
                    self._cost_tape = None
                    self.cost_tape_error = f"{exc.__class__.__name__}: {exc}"
        return self._cost_tape

    def table(self, timeframe: str) -> dict:
        """Bars of a timeframe: close times, decision times and every feature of FEATURE_SET, each from that bar and earlier ones."""
        if timeframe not in self._tables:
            frame = self._frame_of(timeframe).sort_values("close_time").reset_index(drop=True)
            features = learning.feature_table(frame)
            names = [name for name in features.columns if name != "close_time"]
            closes = pd.to_datetime(pd.Series(frame["close_time"]), utc=True)
            self._tables[timeframe] = {"frame": frame, "close_time": closes, "decision_ns": closes.to_numpy(dtype="datetime64[ns]").astype(np.int64),
                                       "matrix": features[names].to_numpy(dtype=np.float32)}
        return self._tables[timeframe]

    def labels(self, timeframe: str, hold: int, objective: str) -> dict:
        """`target` as it is, before any limit, and when each label was resolved. `direction` is trained on the sign of `move`'s target."""
        kind = "outcome" if objective == "outcome" else "move"
        key = (timeframe, int(hold), kind)
        if key not in self._labels:
            table = self.table(timeframe)
            if kind == "move":
                made = learning.move_labels(table["frame"], self.label_tape, hold)
                self._labels[key] = {"target": np.asarray(made["target"], dtype=np.float64), "label_end_ns": made["label_end_ns"]}
            else:
                self._labels[key] = self._outcomes(table["decision_ns"], hold)
        return self._labels[key]

    def _outcomes(self, decision_ns: np.ndarray, hold: int) -> dict:
        """Buy result less sell result of `outcome_exit(hold)` for an order decided at each bar close, by the simulator's fill rules."""
        from atlas.atlas_core.labels import LabelSpec, template_outcomes
        from atlas.atlas_core.rewards import execution_template
        from atlas.execution import prepare_tape

        if self._execution is None:
            self._execution = prepare_tape(self.m5)
        exit_ = outcome_exit(hold)
        template = execution_template(exit_["stop_pips"], exit_["reward_risk"])
        outcome = template_outcomes(self._execution, LabelSpec(Decimal(template["stop"]), Decimal(template["target"]), int(hold)))
        closes = outcome["decision_ns"]
        at = np.searchsorted(closes, decision_ns)
        found = (at < len(closes)) & (closes[np.minimum(at, len(closes) - 1)] == decision_ns)
        at = np.minimum(at, len(closes) - 1)
        target = np.where(found, outcome["long_r"][at] - outcome["short_r"][at], np.nan)
        return {"target": target, "label_end_ns": np.where(found & np.isfinite(target), outcome["label_end_ns"][at], -1).astype(np.int64)}


# ----- one walk-forward step ------------------------------------------------------


def prepare_step(matrix: np.ndarray, labels: dict, decision_ns: np.ndarray, objective: str, fold, train_start: datetime) -> dict:
    """Rows, limits and scaling of one step. Every number here comes from the training window of the step."""
    from atlas.ml_research import predictor

    target = labels["target"]
    fit, stop, predict = predictor.fold_rows(decision_ns, labels["label_end_ns"], target, fold.train_end, fold.test_start, fold.test_end, train_start)
    if fit.sum() < MIN_FIT_ROWS or stop.sum() < MIN_STOP_ROWS:
        raise ValueError(f"too few resolved rows to train on: {int(fit.sum())} to fit and {int(stop.sum())} to stop")
    rows = fit | stop
    held, _ = learning._limited(matrix, rows)
    held = held.astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)        # a feature with no value in the window
        mean, scale = np.nanmean(held[rows], axis=0), np.nanstd(held[rows], axis=0)
    mean[~np.isfinite(mean)] = 0.0
    scale[~(scale > 0)] = 1.0
    standard = np.nan_to_num((held - mean) / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if objective == "direction":
        with np.errstate(invalid="ignore"):
            aim, limits = np.where(np.isfinite(target), (target > 0).astype(np.float64), np.nan), None
    else:
        aim, (low, high) = learning._limited(target, rows)
        limits = [float(low), float(high)]
    return {"fit": fit, "stop": stop, "predict": predict, "data": {"held": held, "standard": standard}, "aim": aim, "label_limits": limits}


def validation_loss(objective: str, scores: np.ndarray, aim: np.ndarray) -> float:
    """What settings are compared by, on the validation rows: cross-entropy for a direction, squared error otherwise."""
    if len(scores) == 0 or not np.isfinite(scores).all():
        return float("inf")
    if objective == "direction":
        probability = np.clip(1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30))), 1e-7, 1 - 1e-7)
        return float(-np.mean(aim * np.log(probability) + (1 - aim) * np.log(1 - probability)))
    return float(np.mean((scores - aim) ** 2))


def _varies(spread: float, centre: float) -> bool:
    """True when scores differ from bar to bar by more than rounding error."""
    return bool(np.isfinite(spread) and spread > 1e-12 + 1e-9 * abs(centre))


def train_step(family: str, candidates: list, step: dict, objective: str, target: np.ndarray, *, device: str = "cpu") -> dict:
    """Fit every candidate setting inside the training window, keep the one that is best on the validation rows, and score the period with it."""
    tried, best = [], None
    for number, setting in enumerate(candidates):
        started = time.perf_counter()
        try:
            on_stop, on_predict, details = families.fit(family, setting, step["data"], step["aim"], step["fit"], step["stop"], step["predict"], objective,
                                                        device=device, seed=families.SEED + number)
            loss = validation_loss(objective, on_stop, step["aim"][step["stop"]])
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            on_stop, on_predict, details, loss = None, None, {"error": f"{exc.__class__.__name__}: {exc}"}, float("inf")
        tried.append({"setting": number, "validation_loss": loss if np.isfinite(loss) else None, "seconds": round(time.perf_counter() - started, 2), **details})
        if np.isfinite(loss) and (best is None or loss < best[0]):
            best = (loss, number, on_stop, on_predict)
    if best is None:
        raise ValueError("no setting of this family could be fitted")
    _, chosen, on_stop, on_predict = best
    centre, typical = float(np.mean(on_stop)), float(np.std(on_stop))
    if _varies(typical, centre):
        z_stop, z_predict = (on_stop - centre) / typical, (on_predict - centre) / typical
    else:
        # The model says the same for every bar. Dividing by a spread that is only rounding error would turn that into signals.
        typical, z_stop, z_predict = 0.0, np.full(len(on_stop), np.nan), np.full(len(on_predict), np.nan)
    # Scores are kept as 32-bit numbers, so that a step read back from the bundle is the step that was trained, to the last digit.
    z_stop, z_predict = z_stop.astype(np.float32).astype(np.float64), z_predict.astype(np.float32).astype(np.float64)
    return {"chosen": chosen, "tried": tried, "centre": centre, "typical_size": typical, "z_stop": z_stop, "z_predict": z_predict,
            "fit_rows": int(step["fit"].sum()), "stop_rows": int(step["stop"].sum()), "predicted_rows": int(step["predict"].sum()), "label_limits": step["label_limits"],
            # Judged against the label as it was, by rank, as in V2.0.17.
            "information": learning._information(z_predict, target[step["predict"]])}


# ----- the bundle -----------------------------------------------------------------


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str), encoding="utf-8")
    os.replace(temporary, path)


def _host(device: str) -> dict:
    found = {"platform": platform.platform(), "python": platform.python_version(), "device": device}
    for name in ("torch", "xgboost", "lightgbm", "catboost", "numpy", "pandas"):
        try:
            found[name] = __import__(name).__version__
        except Exception:
            found[name] = None
    try:
        import torch

        if device == "cuda" and torch.cuda.is_available():
            found["graphics_card"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return found


class Bundle:
    """The folder a training run writes: one record and one predictions file for each finished model, and a manifest that lists them."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.records: dict = {}
        self.entries: dict = {}
        for path in sorted((self.folder / "models").glob("*.json")) if (self.folder / "models").exists() else []:
            raw = path.read_bytes()
            record = json.loads(raw.decode("utf-8"))
            self.records[int(record["id"])] = record
            self.entries[int(record["id"])] = {"id": int(record["id"]), "record": f"models/{path.name}", "record_sha256": sha256_bytes(raw), "predictions_sha256": record["sha256"]}

    def has(self, key: int) -> bool:
        return int(key) in self.records

    def unit_paths(self, key: int, fold_id: str) -> tuple:
        base = self.folder / "units" / str(int(key))
        return base / f"{fold_id}.json", base / f"{fold_id}.npz"

    def load_unit(self, key: int, fold_id: str, predicted_rows: int, stop_rows: int) -> dict | None:
        """A finished step of an earlier run, if it is whole and is for the same rows."""
        about, arrays = self.unit_paths(key, fold_id)
        if not about.exists() or not arrays.exists():
            return None
        try:
            step = json.loads(about.read_text(encoding="utf-8"))
            with np.load(arrays) as stored:
                step["z_predict"], step["z_stop"] = stored["z_predict"].astype(np.float64), stored["z_stop"].astype(np.float64)
        except Exception:
            return None
        if len(step["z_predict"]) != predicted_rows or len(step["z_stop"]) != stop_rows:
            return None
        return step

    def save_unit(self, key: int, fold_id: str, step: dict) -> None:
        about, arrays = self.unit_paths(key, fold_id)
        arrays.parent.mkdir(parents=True, exist_ok=True)
        temporary = arrays.with_name(arrays.name + ".tmp")
        with open(temporary, "wb") as handle:
            np.savez(handle, z_predict=step["z_predict"].astype(np.float32), z_stop=step["z_stop"].astype(np.float32))
        os.replace(temporary, arrays)
        _write_json(about, {name: value for name, value in step.items() if name not in ("z_predict", "z_stop")})

    def save_model(self, record: dict, close_time: pd.Series, scaled: np.ndarray) -> dict:
        key = int(record["id"])
        target = self.folder / "predictions" / f"{key}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame({"close_time": pd.to_datetime(pd.Series(close_time).reset_index(drop=True), utc=True), "z": np.asarray(scaled, dtype=np.float64)}).dropna().reset_index(drop=True)
        temporary = target.with_name(target.name + ".tmp")
        table.to_parquet(temporary, index=False)
        os.replace(temporary, target)
        record = {**record, "predictions": f"predictions/{key}.parquet", "sha256": sha256_bytes(target.read_bytes()), "rows": int(len(table))}
        path = self.folder / "models" / f"{key}.json"
        _write_json(path, record)
        self.records[key] = record
        self.entries[key] = {"id": key, "record": f"models/{key}.json", "record_sha256": sha256_bytes(path.read_bytes()), "predictions_sha256": record["sha256"]}
        return record

    def write_manifest(self, about: dict) -> None:
        # Models before the ensembles made of them: that is the order they are taken in.
        order = sorted(self.entries, key=lambda key: (self.records[key]["definition"]["kind"] == "model_ensemble", self.records[key].get("finished_utc", ""), key))
        _write_json(self.folder / MANIFEST, {"format": BUNDLE_FORMAT, "spec_version": SPEC_VERSION, "evaluator_version": EVALUATOR_VERSION, "code_hash": code_hash(),
                                             "updated_utc": datetime.now(UTC).isoformat(), **about, "models": [self.entries[key] for key in order]})

    def fail(self, what: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / "failures.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"utc": datetime.now(UTC).isoformat(), **what}, sort_keys=True, default=str) + "\n")

    def write_summary(self, about: dict) -> None:
        def number(value, form="+.2f"):
            return "" if value is None else format(value, form)

        records = list(self.records.values())
        lines = [
            "# Atlas machine learning engine: one training run",
            "",
            f"Updated {datetime.now(UTC).isoformat()[:19]} UTC. Spec {SPEC_VERSION}, evaluator {EVALUATOR_VERSION}. {about.get('state', '')}",
            "",
            "Research years 2011 to 2023 only. Every number below is for months the model had not trained on.",
            "A relationship is a mid-price move less an estimated cost. It is not a profit, and nothing here has been through the screen.",
            "None of this is counted yet. Copy this whole folder into `research\\ml_inbox\\` on the PC: the research engine counts every setting and every model, "
            "tests each model's signal again, and builds a strategy only where the relationship pays its costs in every period.",
            "",
            f"- Models finished: **{len(records)}** of {about.get('planned_models', '?')} planned. Settings compared: **{sum(len(record.get('settings', [])) for record in records)}**.",
            f"- Trained on: {about.get('host', {}).get('graphics_card') or about.get('host', {}).get('device', '')}.",
            "",
        ]
        previewed = [record for record in records if record.get("preview")]
        if records and not previewed:
            lines += ["The financing schedule was not beside the package, so the cost of each relationship is not shown here. The research engine computes it when it takes the folder in.", ""]
        lines += ["| Model | Objective | Bars | Hold, min | Features | Settings | Prediction against outcome, by period | Signals | Pips before costs | Cost | After | t after | Verdict |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

        def rank(record):
            preview = record.get("preview") or {}
            value = preview.get("pooled", {}).get("net_t")
            return -1e9 if value is None else value

        for record in sorted(records, key=lambda record: -rank(record)):
            found = ", ".join(f"{name[1:]} {number(value, '+.3f') or 'none'}" for name, value in record["information"].items())
            pooled = (record.get("preview") or {}).get("pooled", {})
            lines.append(f"| {record['family']} | {record['objective']} | {record['timeframe']} | {record['hold']} | {record['feature_set']} | {len(record.get('settings', [])) or len(record.get('members', []))} | "
                         f"{found} | {pooled.get('events', '')} | {number(pooled.get('gross_pips'))} | {number(pooled.get('cost_pips'), '.2f')} | {number(pooled.get('net_pips'))} | "
                         f"{number(pooled.get('net_t'))} | {(record.get('preview') or {}).get('status', '').replace('_', ' ')} |")
        lines += ["", "Prediction against outcome is a rank correlation: 1 is perfect, 0 is a coin toss. 'After' is pips a signal after the estimated cost; a strategy needs it "
                  "positive in every period with a t of 2 before one is even built, and the screen then asks for much more.", ""]
        if about.get("problems"):
            lines += ["## Not trained in this run", "", "Nothing of these is in the bundle, so nothing of them is counted. The next run tries each again, except one left out for ending the process.", ""]
            lines += [f"- {problem['model']} {problem['objective']} {problem['timeframe']} {problem['hold']}m: {problem['error']}" for problem in about["problems"]] + [""]
        temporary = self.folder / (SUMMARY + ".tmp")
        temporary.write_text("\n".join(lines), encoding="utf-8")
        os.replace(temporary, self.folder / SUMMARY)


def preview(history: History, scaled: np.ndarray, decision_ns: np.ndarray, hold: int, folds) -> dict | None:
    """The relationship test the engine will make of a model's signal, where the financing schedule is at hand. Shown, never recorded as the result."""
    tape = history.cost_tape
    if tape is None:
        return None
    from atlas.research_engine.engine import _compact

    directions = np.zeros(len(scaled), dtype=int)
    with np.errstate(invalid="ignore"):
        directions[scaled >= 1.0] = 1
        directions[scaled <= -1.0] = -1
    result = _compact(relationship_test(directions, decision_ns, tape, int(hold), learning.period_bounds(folds)))
    outcome = verdict(result)
    return {"pooled": result["pooled"], "period_net_pips": {name: part["net_pips"] for name, part in result["periods"].items()},
            "status": "no_information" if outcome["reverse"] else outcome["status"]}


# ----- the run --------------------------------------------------------------------


def jobs(plan, objectives, family_names, feature_sets) -> list:
    """Every model of a run, simplest family first, so that a run cut short has its baselines."""
    order = [family for family in families.FAMILIES if family in family_names]
    return [(family, timeframe, int(hold), objective, feature_set) for family in order for timeframe, hold in plan for objective in objectives for feature_set in feature_sets]


def run_training(history: History, out_dir: Path = DEFAULT_DIR, *, plan=None, objectives=OBJECTIVES, family_names=families.FAMILIES, feature_sets=("all",), search: str = "standard",
                 minutes: float | None = None, device: str = "auto", folds=None, train_start: datetime | None = None, ensembles: bool = True, retry: bool = False, say=None) -> dict:
    """Train every model of the plan that the bundle does not hold yet, until it is done, the time is up or `STOP` exists in the folder.

    A step that was finished by an earlier run is read back and not trained again. A model during whose training the process has
    ended `MAX_DEATHS` times is left out and listed, so that one crashing library cannot stop every later run; `retry` tries it again.
    """
    from atlas.local_research.screen import SCREEN_FOLDS

    say = say if say is not None else (lambda line: print(f"{datetime.now(UTC).strftime('%H:%M:%S')}Z {line}", flush=True))
    folds = tuple(SCREEN_FOLDS if folds is None else folds)
    plan = tuple(learning.PLAN if plan is None else plan)
    train_start = train_start or datetime(TRAIN_START_YEAR, 1, 1, tzinfo=UTC)
    device = families.resolve_device(device)
    for name, allowed, given in (("objective", OBJECTIVES, objectives), ("family", families.FAMILIES, family_names), ("feature set", FEATURE_SETS, feature_sets)):
        unknown = [value for value in given if value not in allowed]
        if unknown:
            raise ValueError(f"unknown {name} {unknown}; known: {', '.join(allowed)}")
    if search not in SEARCH_SIZES:
        raise ValueError(f"a search is one of {', '.join(SEARCH_SIZES)}")
    out_dir = Path(out_dir)
    bundle = Bundle(out_dir)
    todo = jobs(plan, objectives, family_names, feature_sets)
    about = {"created_utc": datetime.now(UTC).isoformat(), "host": _host(device), "search": search,
             "plan": {"timeframes_and_holds": [list(pair) for pair in plan], "objectives": list(objectives), "families": [family for family in families.FAMILIES if family in family_names],
                      "feature_sets": list(feature_sets)}, "planned_models": len(todo), "state": "Running."}
    deadline = None if minutes is None else time.monotonic() + float(minutes) * 60
    counts = {"trained_steps": 0, "resumed_steps": 0, "models": 0, "already_done": 0, "ensembles": 0, "failed": 0}
    stopped = None
    problems: list = []

    def halt() -> str | None:
        if (out_dir / STOP_FILE).exists():
            return "stop_file"
        if deadline is not None and time.monotonic() >= deadline:
            return "deadline"
        return None

    for position, (family, timeframe, hold, objective, feature_set) in enumerate(todo, start=1):
        count = search_count(family, search)
        definition = model_definition(family, objective, timeframe, hold, folds, feature_set, count)
        key = learning.model_id(definition)
        if bundle.has(key):
            counts["already_done"] += 1
            continue
        stopped = halt()
        if stopped:
            break
        label = f"[{position}/{len(todo)}] {family} {objective} {timeframe} {hold}m" + ("" if feature_set == "all" else f" ({feature_set} features)")
        attempt_path = out_dir / "units" / str(key) / "attempt.json"
        attempt = json.loads(attempt_path.read_text(encoding="utf-8")) if attempt_path.exists() else {"state": "idle", "deaths": 0}
        if retry:
            attempt["deaths"] = 0
        elif attempt["state"] == "running":
            attempt["deaths"] += 1          # the last run ended while this model was being trained
        if attempt["deaths"] >= MAX_DEATHS:
            counts["failed"] += 1
            problem = {"model": family, "objective": objective, "timeframe": timeframe, "hold": hold, "feature_set": feature_set,
                       "error": f"the process ended {attempt['deaths']} times while this model was being trained; it is left out. Run with --retry to try it again"}
            problems.append(problem)
            bundle.fail(problem)
            _write_json(attempt_path, {**attempt, "state": "idle"})
            say(f"{label}: LEFT OUT, {problem['error']}")
            continue
        _write_json(attempt_path, {**attempt, "state": "running"})
        started = time.perf_counter()
        try:
            table, labels = history.table(timeframe), history.labels(timeframe, hold, objective)
            columns = [FEATURE_SET.index(text) for text in definition["features"]]
            matrix = table["matrix"][:, columns]
            candidates = definition["search"]["settings"]
            scaled = np.full(len(matrix), np.nan)
            steps = []
            for fold in folds:
                step = prepare_step(matrix, labels, table["decision_ns"], objective, fold, train_start)
                done = bundle.load_unit(key, fold.fold_id, int(step["predict"].sum()), int(step["stop"].sum()))
                if done is None:
                    stopped = halt()
                    if stopped:
                        break
                    done = {"period": fold.fold_id, "trained_to": fold.train_end.isoformat(), **train_step(family, candidates, step, objective, labels["target"], device=device)}
                    bundle.save_unit(key, fold.fold_id, done)
                    counts["trained_steps"] += 1
                else:
                    counts["resumed_steps"] += 1
                scaled[step["predict"]] = done["z_predict"]
                steps.append({name: value for name, value in done.items() if name not in ("z_predict", "z_stop")})
            if stopped:
                break
            losses = [{"definition": setting_definition(family, objective, timeframe, hold, folds, feature_set, setting),
                       "validation_loss": {step["period"]: step["tried"][number]["validation_loss"] for step in steps}} for number, setting in enumerate(candidates)]
            record = {"id": key, "definition": definition, "family": family, "objective": objective, "timeframe": timeframe, "hold": hold, "feature_set": feature_set,
                      # One setting is the model itself: nothing was compared, so there is no separate experiment to count.
                      "settings": losses if len(candidates) > 1 else [], "steps": steps, "information": {step["period"]: step["information"] for step in steps},
                      "preview": preview(history, scaled, table["decision_ns"], hold, folds), "seconds": round(time.perf_counter() - started, 1),
                      "finished_utc": datetime.now(UTC).isoformat(), "device": device}
            bundle.save_model(record, table["close_time"], scaled)
            counts["models"] += 1
            shown = ", ".join(f"{name[1:]} {'none' if value is None else format(value, '+.3f')}" for name, value in record["information"].items())
            after = (record["preview"] or {}).get("pooled", {}).get("net_pips")
            say(f"{label}: {len(candidates)} settings, prediction against outcome {shown}" + ("" if after is None else f", {after:+.2f} pips after costs ({record['preview']['status']})")
                + f", {record['seconds']:.0f} s")
        except Exception as exc:
            counts["failed"] += 1
            problem = {"model": family, "objective": objective, "timeframe": timeframe, "hold": hold, "feature_set": feature_set, "error": f"{exc.__class__.__name__}: {exc}"}
            problems.append(problem)
            bundle.fail({**problem, "trace": traceback.format_exc()[-1500:]})
            say(f"{label}: FAILED, {exc.__class__.__name__}: {exc}")
        finally:
            _write_json(attempt_path, {**attempt, "state": "idle"})
        bundle.write_manifest({**about, "counts": counts})
        bundle.write_summary({**about, "problems": problems})

    if not stopped and ensembles:
        for timeframe, hold in plan:
            for objective in objectives:
                for feature_set in feature_sets:
                    stopped = halt()
                    if stopped:
                        break
                    members = []
                    for family in families.FAMILIES:
                        if family in family_names:
                            key = learning.model_id(model_definition(family, objective, timeframe, int(hold), folds, feature_set, search_count(family, search)))
                            if bundle.has(key):
                                members.append(key)
                    if len(members) < 2:
                        continue
                    definition = ensemble_definition(objective, timeframe, int(hold), folds, feature_set, members)
                    key = learning.model_id(definition)
                    if bundle.has(key):
                        continue
                    try:
                        table, labels = history.table(timeframe), history.labels(timeframe, hold, objective)
                        matrix = table["matrix"][:, [FEATURE_SET.index(text) for text in feature_names(feature_set)]]
                        scaled, steps = np.full(len(matrix), np.nan), []
                        for fold in folds:
                            step = prepare_step(matrix, labels, table["decision_ns"], objective, fold, train_start)
                            parts = [bundle.load_unit(member, fold.fold_id, int(step["predict"].sum()), int(step["stop"].sum())) for member in members]
                            if any(part is None for part in parts):
                                raise ValueError("a member's step is missing from the bundle")
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", category=RuntimeWarning)    # a member with no score in this step
                                on_stop = np.nanmean(np.vstack([part["z_stop"] for part in parts]), axis=0)
                                on_predict = np.nanmean(np.vstack([part["z_predict"] for part in parts]), axis=0)
                                typical = float(np.nanstd(on_stop))
                            z = on_predict / typical if _varies(typical, 0.0) else np.full(len(on_predict), np.nan)
                            z = z.astype(np.float32).astype(np.float64)
                            scaled[step["predict"]] = z
                            steps.append({"period": fold.fold_id, "trained_to": fold.train_end.isoformat(), "typical_size": typical, "predicted_rows": int(step["predict"].sum()),
                                          "members_with_a_score": int(sum(1 for part in parts if np.isfinite(part["z_predict"]).any())),
                                          "information": learning._information(z, labels["target"][step["predict"]])})
                        record = {"id": key, "definition": definition, "family": "ensemble", "objective": objective, "timeframe": timeframe, "hold": int(hold), "feature_set": feature_set,
                                  "members": definition["members"], "settings": [], "steps": steps, "information": {step["period"]: step["information"] for step in steps},
                                  "preview": preview(history, scaled, table["decision_ns"], hold, folds), "seconds": 0.0, "finished_utc": datetime.now(UTC).isoformat(), "device": device}
                        bundle.save_model(record, table["close_time"], scaled)
                        counts["ensembles"] += 1
                        say(f"ensemble {objective} {timeframe} {hold}m of {len(members)} models: prediction against outcome "
                            + ", ".join(f"{name[1:]} {'none' if value is None else format(value, '+.3f')}" for name, value in record["information"].items()))
                    except Exception as exc:
                        counts["failed"] += 1
                        problem = {"model": "ensemble", "objective": objective, "timeframe": timeframe, "hold": hold, "feature_set": feature_set, "error": f"{exc.__class__.__name__}: {exc}"}
                        problems.append(problem)
                        bundle.fail(problem)
                        say(f"ensemble {objective} {timeframe} {hold}m: FAILED, {exc.__class__.__name__}: {exc}")
                if stopped:
                    break
            if stopped:
                break

    left = sum(1 for family, timeframe, hold, objective, feature_set in todo
               if not bundle.has(learning.model_id(model_definition(family, objective, timeframe, hold, folds, feature_set, search_count(family, search)))))
    state = ("Finished." if not stopped and not left else f"Stopped ({stopped or 'failures'}); {left} models left. Run it again to go on from here.")
    about["state"] = state
    bundle.write_manifest({**about, "counts": counts, "stopped": stopped, "models_left": left})
    bundle.write_summary({**about, "problems": problems})
    summary = {"stopped": stopped, "models_in_bundle": len(bundle.records), "models_left": left, **counts, "out": str(out_dir)}
    say(json.dumps(summary))
    return summary


def smoke(history: History, *, family_names=families.FAMILIES, objectives=OBJECTIVES, device: str = "auto", folds=None, train_start: datetime | None = None,
          timeframe: str = "H4", hold: int = 1440, say=None) -> dict:
    """Fit every family once, briefly, on real rows, and say only whether it ran.

    This is a check of the installation and the graphics card. It writes nothing, and it neither computes nor shows any number about
    the months a model had not trained on, so it is not a look at them and nothing is counted for it.
    """
    from atlas.local_research.screen import SCREEN_FOLDS

    say = say if say is not None else (lambda line: print(line, flush=True))
    fold = tuple(SCREEN_FOLDS if folds is None else folds)[0]
    train_start = train_start or datetime(TRAIN_START_YEAR, 1, 1, tzinfo=UTC)
    device = families.resolve_device(device)
    kept = families.ROUNDS, families.PATIENCE, families.MAX_EPOCHS
    families.ROUNDS, families.PATIENCE, families.MAX_EPOCHS = 20, 5, 1
    failures = []
    try:
        say(f"smoke test on {device}: {timeframe} bars, {hold} minute hold, one short fit of each family for each objective")
        table = history.table(timeframe)
        for objective in objectives:
            labels = history.labels(timeframe, hold, objective)
            step = prepare_step(table["matrix"], labels, table["decision_ns"], objective, fold, train_start)
            for family in [name for name in families.FAMILIES if name in family_names]:
                started = time.perf_counter()
                try:
                    on_stop, on_predict, _ = families.fit(family, families.settings(family, 1)[0], step["data"], step["aim"], step["fit"], step["stop"], step["predict"], objective, device=device)
                    if not (np.isfinite(on_stop).all() and len(on_predict) == int(step["predict"].sum())):
                        raise FloatingPointError("the fit did not give a finite score for every row")
                    say(f"  ok      {family:<12}{objective:<10}{time.perf_counter() - started:5.1f} s")
                except Exception as exc:
                    failures.append({"model": family, "objective": objective, "error": f"{exc.__class__.__name__}: {exc}"})
                    say(f"  FAILED  {family:<12}{objective:<10}{exc.__class__.__name__}: {exc}")
        say("financing schedule: " + ("found, each model's relationship test will be shown" if history.cost_tape is not None
                                       else "not found beside the package; costs will be computed on the PC only"))
    finally:
        families.ROUNDS, families.PATIENCE, families.MAX_EPOCHS = kept
    say("smoke test passed" if not failures else f"smoke test: {len(failures)} of the fits failed")
    return {"device": device, "failures": failures}
