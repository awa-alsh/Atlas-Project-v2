"""The research loop (spec V2.0.6, V2.0.12, built as V2.0.16).

One hypothesis at a time:

1. take the next hypothesis from the catalog, the language model or the sampler;
2. look it up in research memory: an exact repeat is skipped, and so is one more
   variation of numbers on a shape that has already failed several times;
3. write it down in memory;
4. test the relationship (`relationships.relationship_test`) and count the test;
5. if the move is the other way in every period, open the opposite claim as a
   new hypothesis and test and count that too;
6. only if a relationship is positive after costs in every period and
   distinguishable from zero, build two strategy variants on it and put them
   through the idea screen, which simulates and counts them;
7. record what was found and what kind of failure it was;
8. rewrite the report.

The loop computes no profit. Step 4 measures mid-price moves and estimates
costs; step 6 is `atlas.execution.simulate` through `screen_and_record`.
Nothing from 2024 on is read. The model, when used, only supplies text that is
parsed as a hypothesis.

Stop it by creating `STOP` in the engine folder; it finishes the hypothesis in hand.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from atlas.atlas_core.accounting import record_experiment, research_count
from atlas.atlas_core.timealign import ns
from atlas.local_research.evaluate import DiscoveryContext, make_candidate
from atlas.local_research.screen import DEFAULT_DIR as SCREEN_DIR
from atlas.local_research.screen import SCREEN_FOLDS, luck_hurdle, screen_and_record
from atlas.research_engine import bundles
from atlas.research_engine import decisions
from atlas.research_engine import hypotheses as sources
from atlas.research_engine import learning
from atlas.research_engine.expressions import parse, signal, skeleton, use_registry
from atlas.research_engine.memory import DEFAULT_DIR as MEMORY_DIR
from atlas.research_engine.memory import Memory, import_idea_reports
from atlas.research_engine.relationships import MoveTape, build_move_tape, relationship_test, verdict

UTC = timezone.utc
DEFAULT_DIR = Path("research") / "engine"
STOP_FILE = "STOP"
REPORT_NAME = "REPORT.md"
STATUS_NAME = "status.json"
SIGNAL_TIMEFRAMES = ("M15", "M30", "H1", "H4", "D")
SEED = 17
# How many hypotheses of one expression shape on one timeframe are tested before more of the same are refused,
# unless one of them came to something. This is what stops the loop from grinding parameters.
MAX_VARIATIONS = 6
PROMISING = ("promoted", "passed_screen", "failed_screen", "too_uncertain")
# One turn in this many belongs to the model while the catalog still has entries; after that every turn does.
MODEL_EVERY = 3
# After the catalog, one turn in this many is a sampled hypothesis whatever the model is doing.
SAMPLE_EVERY = 4
# Seconds a turn takes at least, once the catalog is done. A sampled test takes milliseconds, and every test
# raises the hurdle for everything else: the pace is deliberate.
MIN_SECONDS_PER_TURN = 6.0
MODEL_PATIENCE = 3
# Once the catalog is done, one turn in this many trains a model, until the plan of `learning.PLAN` and then that of
# `decisions.PLAN` (V2.0.20) are finished.
ML_EVERY = 5
# The exit of the strategies built on a promoted relationship, by hold in minutes: (wide stop, tight stop) in pips.
# The wide stop is about two and a half times the average move over that hold, so that the trade is the
# relationship that was measured and not its stop; the tight one is half of that. Written before any was run.
STOPS_BY_HOLD = {30: (15, 8), 60: (20, 10), 120: (30, 15), 240: (45, 20), 480: (60, 30), 960: (90, 45), 1440: (120, 60), 2880: (180, 90),
                 5760: (240, 120), 7200: (240, 120), 14400: (360, 180)}


def strategy_variants(hypothesis: dict, expression_key: int) -> list:
    """The two strategy variants of a promoted relationship: its hold, a wide stop at 3:1 and a tight stop at 2:1.

    The signal family is `expr` for an expression and `pred` for a trained model's predictions.
    """
    wide, tight = STOPS_BY_HOLD[int(hypothesis["hold"])]
    family = hypothesis.get("family", "expr")
    params = {"id": int(expression_key), "k": int(hypothesis["k"]), "follow": int(hypothesis["follow"])}
    return [
        make_candidate(family, hypothesis["timeframe"], params, None, stop_pips=wide, reward_risk="3.0", hold=int(hypothesis["hold"])),
        make_candidate(family, hypothesis["timeframe"], params, None, stop_pips=tight, reward_risk="2.0", hold=int(hypothesis["hold"])),
    ]


def _compact(result: dict) -> dict:
    """The numbers of a relationship test that memory and the report keep."""
    def cut(part: dict) -> dict:
        return {key: (None if part.get(key) is None else round(float(part[key]), 4)) if key != "events" else part[key]
                for key in ("events", "gross_pips", "cost_pips", "net_pips", "gross_t", "net_t", "share_right")}
    pooled = cut(result["pooled"])
    pooled["financing_pips"] = None if result["pooled"].get("financing_pips") is None else round(float(result["pooled"]["financing_pips"]), 4)
    pooled["longs"], pooled["shorts"] = result["pooled"].get("longs"), result["pooled"].get("shorts")
    return {"hold_minutes": result["hold_minutes"], "pooled": pooled, "periods": {name: cut(part) for name, part in result["periods"].items()}}


def _screen_row(row: dict) -> dict:
    return {
        "candidate_hash": row["candidate_hash"], "stop_pips": row["stop_pips"], "reward_risk": row["reward_risk"], "hold": row["hold"], "t": row["t"], "score": row["score"],
        "closed_trades": row["closed_trades"], "per_trade_r": row["per_trade_r"], "trades_per_month": row["trades_per_month"], "r_per_month": row["r_per_month"],
        "max_drawdown": row["max_drawdown"], "periods": {name: period["score"] for name, period in row["periods"].items()}, "passed": row["passed"], "why_not": row["why_not"],
    }


def _screen_failure(rows: list) -> str:
    reasons = " ".join(reason for row in rows for reason in row["why_not"])
    if "too few trades" in reasons:
        return "inadequate sample size"
    if "lost money in" in reasons:
        return "poor strategy construction: the measured relationship did not survive stops, targets and real fills"
    if "below the luck hurdle" in reasons:
        return "statistical selection luck cannot be ruled out"
    return "did not pass the screen"


class Engine:
    """Everything one research run holds: the candles, the move tape, memory, and where it writes."""

    def __init__(self, context: DiscoveryContext, tape: MoveTape, *, screen_dir: Path = SCREEN_DIR, memory_dir: Path = MEMORY_DIR, out_dir: Path = DEFAULT_DIR, say=None):
        self.context = context
        self.tape = tape
        self.screen_dir, self.memory_dir, self.out_dir = Path(screen_dir), Path(memory_dir), Path(out_dir)
        for folder in (self.screen_dir, self.memory_dir, self.out_dir, self.screen_dir / "engine"):
            folder.mkdir(parents=True, exist_ok=True)
        self.memory = Memory(self.memory_dir)
        self.registry = use_registry(self.memory_dir / "expressions.jsonl")
        self.predictions = learning.use_store(self.memory_dir / "predictions")
        self.periods = [(fold.fold_id, ns(fold.test_start), ns(fold.test_end)) for fold in context.folds]
        self.say = say if say is not None else (lambda line: print(f"{datetime.now(UTC).strftime('%H:%M:%S')}Z {line}", flush=True))
        self.started = datetime.now(UTC)
        self.counts = {"catalog": 0, "model": 0, "sampler": 0, "reversal": 0, "ml": 0, "adopted": 0, "skipped_known": 0, "skipped_variation": 0, "model_unusable": 0, "errors": 0}
        self.seconds = {"relationship": 0.0, "screen": 0.0, "model": 0.0, "training": 0.0}
        self.refused: dict = {}      # bundles and bundle models that were not taken in, and why
        self._models: dict | None = None

    # ----- one hypothesis -----------------------------------------------------

    def relation_of(self, hypothesis: dict) -> tuple:
        """(skeleton key, relation to earlier hypotheses, parent id, refuse) for a hypothesis not yet in memory."""
        shape = f"{skeleton(parse(hypothesis['expression']))}|{hypothesis['timeframe']}"
        earlier = self.memory.with_skeleton(shape)
        if not earlier:
            other_frames = [row for row in self.memory.hypotheses() if row["skeleton"] and row["skeleton"].split("|")[0] == shape.split("|")[0]]
            return (shape, "extension", other_frames[0]["id"], False) if other_frames else (shape, "new", None, False)
        refuse = len(earlier) >= MAX_VARIATIONS and not any(row["status"] in PROMISING for row in earlier)
        return shape, "parameter_variation", earlier[0]["id"], refuse

    def test(self, hypothesis: dict, *, parent: str | None = None, relation: str | None = None) -> dict | None:
        """Write a hypothesis down, test its relationship, count the test and record the verdict. None when it is skipped."""
        claim = sources.definition(hypothesis)
        if self.memory.knows(claim):
            self.counts["skipped_known"] += 1
            return None
        shape, found_relation, found_parent, refuse = self.relation_of(hypothesis)
        if refuse and relation is None:
            self.counts["skipped_variation"] += 1
            return None
        identity = self.memory.add_hypothesis(
            source=hypothesis["source"], statement=hypothesis["statement"], rationale=hypothesis["rationale"], definition=claim,
            category=sources.category(hypothesis["hold"]), skeleton=shape, timeframe=hypothesis["timeframe"], hold_minutes=hypothesis["hold"],
            parent=parent if parent is not None else found_parent, relation=relation or found_relation,
        )
        started = time.perf_counter()
        key, text = self.registry.register(hypothesis["expression"])
        bars = self.context.signals[hypothesis["timeframe"]]
        directions = signal(text, hypothesis["k"], hypothesis["follow"], bars.frame)
        result = _compact(relationship_test(directions, bars.stamp_ns, self.tape, hypothesis["hold"], self.periods))
        self.seconds["relationship"] += time.perf_counter() - started
        outcome = verdict(result)
        # Counted when it is run, whatever it found (spec V2.0.7).
        experiment, _ = record_experiment(self.screen_dir, "relationship_test", claim, engine="mathematical", hypothesis=identity, result={**result["pooled"], "status": outcome["status"]})
        self.memory.add_finding(identity, "relationship", result, experiment_id=experiment)
        summary = {"expression": text, "expression_id": key, "timeframe": hypothesis["timeframe"], "hold": hypothesis["hold"], "k": hypothesis["k"], "follow": hypothesis["follow"],
                   **result["pooled"], "period_net_pips": {name: part["net_pips"] for name, part in result["periods"].items()}, "why": outcome["why"]}
        self.memory.set_status(identity, outcome["status"], summary)
        return {"id": identity, "hypothesis": hypothesis, "expression_id": key, "result": result, "verdict": outcome, "summary": summary}

    def build_and_screen(self, tested: dict) -> dict:
        """Two strategy variants on a promoted relationship, through the idea screen. Each variant is counted there."""
        identity, hypothesis = tested["id"], tested["hypothesis"]
        candidates = strategy_variants(hypothesis, tested["expression_id"])
        label = f"engine_{identity.replace('-', '').lower()}"
        reason = f"{hypothesis['statement']} Reason: {hypothesis['rationale']} Built because the relationship was positive after costs in every period ({identity})."
        started = time.perf_counter()
        body = screen_and_record(self.context, label, reason, candidates, self.screen_dir)
        self.seconds["screen"] += time.perf_counter() - started
        rows = [_screen_row(row) for row in body["variants"]]
        passed = [row for row in rows if row["passed"]]
        for row in rows:
            self.memory.add_finding(identity, "screen", {**row, "luck_hurdle_t": body["luck_hurdle_t"], "N": body["variants_screened_so_far"]}, candidate_hash=row["candidate_hash"], cost_model=body["cost_model"])
        best = max(rows, key=lambda row: -1e9 if row["t"] is None else row["t"])
        summary = {**tested["summary"], "screen": {"best_t": best["t"], "luck_hurdle_t": body["luck_hurdle_t"], "best_per_trade_r": best["per_trade_r"], "best_trades": best["closed_trades"],
                                                   "best_periods": best["periods"], "passed": len(passed), "why_not": best["why_not"],
                                                   "report": f"{label}.json" if passed else f"engine/{label}.json"}}
        if passed:
            self.memory.set_status(identity, "passed_screen", summary, failure_kind=None)
        else:
            self.memory.set_status(identity, "failed_screen", summary, failure_kind=_screen_failure(rows))
            # A report with nothing passed is filed away; one with a pass stays where the book and the validation watcher look.
            report = self.screen_dir / f"{label}.json"
            if report.exists():
                os.replace(report, self.screen_dir / "engine" / report.name)
        return {"rows": rows, "passed": len(passed), "hurdle": body["luck_hurdle_t"]}

    def learn(self, kind: str, timeframe: str, hold: int, base: pd.DataFrame, label_tape: MoveTape, *, device: str = "cuda", train_start=None) -> dict | None:
        """Train one model walk-forward, test its out-of-sample signal as a relationship, and build a strategy only if that pays (V2.0.17).

        `base` is the long history of the timeframe's bars with the other two pairs attached, from the training start on.
        `label_tape` is the M5 tape over the same years; labels are mid moves, so it carries no financing.
        Two experiments are counted: training the model, and testing its signal. None when this model is already in memory.
        """
        claim = learning.model_definition(kind, timeframe, hold, self.context.folds)
        if self.memory.knows(claim):
            self.counts["skipped_known"] += 1
            return None
        count = len(learning.FEATURE_SET)
        statement = f"A {kind} model on {count} features predicts the move of the next {hold} minutes on {timeframe} bars, in units of the recent range."
        rationale = ("Features that say little one at a time may say more together. The model is trained walk-forward, so every month it is judged on is a month it had not seen, "
                     "and it is compared with the other model on the same rows.")
        identity = self.memory.add_hypothesis(source=f"ml_{kind}", statement=statement, rationale=rationale, definition=claim, category=sources.category(hold),
                                              skeleton=f"model:{kind}|{timeframe}", timeframe=timeframe, hold_minutes=hold)
        started = time.perf_counter()
        features = learning.feature_table(base)
        labels = learning.move_labels(base, label_tape, hold)
        scaled, steps = learning.walk_forward(kind, features, labels, self.context.folds, device=device, train_start=train_start)
        self.seconds["training"] += time.perf_counter() - started
        information = {step["period"]: step["information"] for step in steps}
        trained, _ = record_experiment(self.screen_dir, "model_selection", claim, engine="ml", hypothesis=identity, result={"information": information})
        key = self.predictions.save(claim, features["close_time"], scaled)
        self.memory.add_finding(identity, "training", {"model_id": key, "steps": steps}, experiment_id=trained)
        if self._models is not None:
            self._models[key] = claim
        self.counts["ml"] += 1
        return self._judge_model(identity, source=f"ml_{kind}", statement=statement, rationale=rationale, key=key, timeframe=timeframe, hold=hold,
                                 label=f"{kind} model, {count} features", information=information, extra={"trees": {step["period"]: step.get("trees") for step in steps}})

    def learn_decision(self, kind: str, timeframe: str, hold: int, base: pd.DataFrame, label_tape: MoveTape, *, device: str = "cuda", train_start=None) -> dict | None:
        """Train one model with a refit every January and judge the decision a script would make with it (V2.0.20).

        The model, its label, features and settings are those of `learn`. What differs is written in `decisions.py`: one fit for each
        calendar year, and a score that is the forecast in pips over the cost quoted at the bar, on bars that close in the decision
        hours only. That score is stored like any model's and its signal is judged by `_judge_model`, unchanged.
        Two experiments are counted: training the model, and testing its signal. None when this model is already in memory.
        """
        claim = decisions.definition(kind, timeframe, hold, self.context.folds)
        if self.memory.knows(claim):
            self.counts["skipped_known"] += 1
            return None
        count = len(learning.FEATURE_SET)
        hours = f"{decisions.FIRST_HOUR:02d}:00 to {decisions.LAST_HOUR:02d}:59 UTC"
        statement = (f"A {kind} model on {count} features, fitted again every January, forecasts the move of the next {hold} minutes on {timeframe} bars. On bars that close from {hours} "
                     f"it is traded only where that forecast, in pips, is at least the spread quoted at the bar plus {decisions.SLIPPAGE_PIPS:g}.")
        rationale = ("The trained models' average signal moved about as far as a round trip costs, at every hour of the day and with a model up to six years old. A script would act only "
                     "where its forecast covers the cost it can see, in the hours when that cost is smallest and the position is closed before the rollover, with a model at most a year old.")
        identity = self.memory.add_hypothesis(source=f"ml_{kind}", statement=statement, rationale=rationale, definition=claim, category=sources.category(hold),
                                              skeleton=f"decision:{kind}|{timeframe}", timeframe=timeframe, hold_minutes=hold)
        started = time.perf_counter()
        features = learning.feature_table(base)
        labels = learning.move_labels(base, label_tape, hold)
        inside = np.zeros(len(base), dtype=bool)
        for _, start, end in self.periods:
            inside |= (labels["decision_ns"] >= start) & (labels["decision_ns"] <= end)
        forecast, steps = decisions.forecast_walk(kind, features, labels, decisions.yearly_refits(self.context.folds), device=device, train_start=train_start, inside=inside)
        score = decisions.scores(base, forecast)
        self.seconds["training"] += time.perf_counter() - started
        information = decisions.information(forecast, score, labels["target"], labels["decision_ns"], self.periods)
        trained, _ = record_experiment(self.screen_dir, "model_selection", claim, engine="ml", hypothesis=identity, result={"information": information})
        key = self.predictions.save(claim, features["close_time"], score)
        with np.errstate(invalid="ignore"):
            above = int((np.abs(score) >= 1.0).sum())
        self.memory.add_finding(identity, "training", {"model_id": key, "steps": steps, "bars_forecast": int(np.isfinite(forecast).sum()), "bars_with_a_score": int(np.isfinite(score).sum()),
                                                       "bars_where_the_forecast_covers_the_cost": above}, experiment_id=trained)
        if self._models is not None:
            self._models[key] = claim
        self.counts["ml"] += 1
        return self._judge_model(identity, source=f"ml_{kind}", statement=statement, rationale=rationale, key=key, timeframe=timeframe, hold=hold,
                                 label=f"{kind} model refit yearly, forecast against cost, {decisions.FIRST_HOUR:02d}:00-{decisions.LAST_HOUR:02d}:59 UTC", information=information,
                                 extra={"objective": "move", "decision": "forecast_against_cost", "refits": len(steps), "trees": {step["step"]: step.get("trees") for step in steps}})

    def _judge_model(self, identity: str, *, source: str, statement: str, rationale: str, key: int, timeframe: str, hold: int, label: str, information: dict, extra: dict | None = None) -> dict:
        """Test the signal of a model whose out-of-sample predictions are stored, count the test, and build a strategy only if the relationship pays.

        The same for a model trained here (`learn`) and one taken in from a bundle (`adopt`).
        """
        signal_claim = {"kind": "model_signal", "pair": "EUR_USD", "model_id": key, "timeframe": timeframe, "hold": int(hold), "k": 10, "follow": 1}
        bars = self.context.signals[timeframe]
        started = time.perf_counter()
        directions = learning.prediction_signal(key, 10, 1, bars.frame)
        result = _compact(relationship_test(directions, bars.stamp_ns, self.tape, hold, self.periods))
        self.seconds["relationship"] += time.perf_counter() - started
        outcome = verdict(result)
        if outcome["reverse"]:
            # A model whose predictions point the wrong way out of sample is wrong; trading against it would be a second look.
            outcome = {"promote": False, "reverse": False, "status": "no_information", "why": "out of sample the predictions pointed the wrong way"}
        tested_id, _ = record_experiment(self.screen_dir, "relationship_test", signal_claim, engine="ml", hypothesis=identity, result={**result["pooled"], "status": outcome["status"]})
        self.memory.add_finding(identity, "relationship", result, experiment_id=tested_id)
        summary = {"expression": label, "expression_id": key, "family": "pred", "timeframe": timeframe, "hold": int(hold), "k": 10, "follow": 1, **result["pooled"],
                   "period_net_pips": {name: part["net_pips"] for name, part in result["periods"].items()}, "why": outcome["why"], "information": information, **(extra or {})}
        self.memory.set_status(identity, outcome["status"], summary)
        tested = {"id": identity, "hypothesis": {"source": source, "statement": statement, "rationale": rationale, "expression": label, "timeframe": timeframe, "hold": int(hold),
                                                 "k": 10, "follow": 1, "family": "pred"}, "expression_id": key, "result": result, "verdict": outcome, "summary": summary}
        shown = ", ".join(f"{name[1:]} {'none' if value is None else format(value, '+.3f')}" for name, value in information.items())
        line = self._line(tested) + f" | prediction against outcome: {shown}"
        if outcome["promote"]:
            screened = self.build_and_screen(tested)
            best = max((row["t"] for row in screened["rows"] if row["t"] is not None), default=None)
            self.say(line + f" -> PROMOTED; strategy t {'none' if best is None else format(best, '+.2f')} against {screened['hurdle']:.2f}, {'PASSED' if screened['passed'] else 'did not pass'}")
            tested["screen"] = screened
        else:
            self.say(line)
        return tested

    def model_about(self, key: int) -> dict | None:
        """The definition of the trained model with this id in research memory, or None."""
        if self._models is None:
            self._models = {learning.model_id(row["definition"]): row["definition"] for row in self.memory.hypotheses() if row["source"].startswith("ml_")}
        return self._models.get(int(key))

    def adopt(self, bundle: Path, manifest: dict, record: dict) -> dict | None:
        """Take in one model of a training run's bundle (V2.0.18): check it, count everything it tried, store its predictions and judge its signal.

        Counted, whatever the model found: each setting that was compared (`hyperparameter`), the model (`model_selection`) and the test of
        its signal (`relationship_test`). None when the model is already in memory. `BundleRefused` when it is not one this research may take in;
        nothing is written or counted for a refused model.
        """
        from atlas.research_engine import trainer

        claim = record["definition"]
        if self.memory.knows(claim):
            self.counts["skipped_known"] += 1
            return None
        bundles.check_definition(record, self.context.folds, known_members=self.model_about)
        timeframe, hold, family, objective = claim["timeframe"], int(claim["hold"]), claim["model"], claim["objective"]
        if timeframe not in self.context.signals:
            raise bundles.BundleRefused(f"this run has no {timeframe} bars")
        stamps, values = bundles.read_predictions(bundle, record)
        bundles.check_predictions(stamps, values, self.context.signals[timeframe].stamp_ns, self.periods)

        question = {"move": f"the move of the next {hold} minutes in units of the recent range", "direction": f"whether the price is higher {hold} minutes later",
                    "outcome": f"the buy result less the sell result of the exit described by its label ({claim['label']})"}[objective]
        own = "" if claim["feature_set"] == "all" else ", using EUR_USD's own features only"
        if family == "ensemble":
            statement = f"The average of {len(claim['members'])} trained models predicts {question} on {timeframe} bars{own}."
            rationale = "Models that err in different ways may err less together. The members are every model family trained on this question, with equal weight; none was picked by its result."
            label = f"ensemble of {len(claim['members'])} models, {objective}"
        else:
            tried = len(claim["search"]["settings"])
            statement = f"A {family} model on {len(claim['features'])} features predicts {question} on {timeframe} bars{own}."
            rationale = (f"Features that say little one at a time may say more together. {tried} setting{'s were' if tried != 1 else ' was'} compared inside each training window "
                         "and the period predicted took no part in the choice, so every month the model is judged on is a month it had not seen.")
            label = f"{family} model, {objective}, {len(claim['features'])} features"
        identity = self.memory.add_hypothesis(source=f"ml_{family}", statement=statement, rationale=rationale, definition=claim, category=sources.category(hold),
                                              skeleton=f"model:{family}:{objective}|{timeframe}", timeframe=timeframe, hold_minutes=hold)
        for setting in record.get("settings", []):
            record_experiment(self.screen_dir, "hyperparameter", setting["definition"], engine="ml", hypothesis=identity, result={"validation_loss": setting["validation_loss"]})
        trained, _ = record_experiment(self.screen_dir, "model_selection", claim, engine="ml", hypothesis=identity, result={"information": record["information"]})
        key = self.predictions.save(claim, pd.to_datetime(pd.Series(stamps), utc=True), values)
        same_code = manifest.get("code_hash") == trainer.code_hash()
        self.memory.add_finding(identity, "training", {"model_id": key, "steps": record["steps"], "bundle": Path(bundle).name, "trained_on": manifest.get("host"),
                                                       "code_hash": manifest.get("code_hash"), "same_code_as_this_computer": same_code,
                                                       "settings_counted": len(record.get("settings", []))}, experiment_id=trained)
        if self._models is not None:
            self._models[key] = claim
        self.counts["adopted"] += 1
        return self._judge_model(identity, source=f"ml_{family}", statement=statement, rationale=rationale, key=key, timeframe=timeframe, hold=hold, label=label,
                                 information=record["information"], extra={"objective": objective, "settings": len(record.get("settings", [])) or 1, "bundle": Path(bundle).name,
                                                                           "same_code_as_this_computer": same_code})

    def investigate(self, hypothesis: dict) -> dict | None:
        """The whole path for one hypothesis: relationship, the opposite claim if the data points that way, and a strategy if justified."""
        tested = self.test(hypothesis)
        if tested is None:
            return None
        self.counts[hypothesis["source"]] = self.counts.get(hypothesis["source"], 0) + 1
        line = self._line(tested)
        if tested["verdict"]["reverse"]:
            opposite = {**hypothesis, "source": "reversal", "follow": 1 - hypothesis["follow"],
                        "statement": f"The opposite of {tested['id']}: {'with' if hypothesis['follow'] == 0 else 'against'} the sign of {hypothesis['expression']} on {hypothesis['timeframe']}, over {hypothesis['hold']} minutes",
                        "rationale": f"{tested['id']} claimed the other side and the data moved against it in every period. This is that observation stated as a claim, tested and counted as a new experiment."}
            flipped = self.test(opposite, parent=tested["id"], relation="reversal")
            if flipped is not None:
                self.counts["reversal"] += 1
                self.say(line + f" -> opposite opened as {flipped['id']}")
                tested, line = flipped, self._line(flipped)
        if tested["verdict"]["promote"]:
            screened = self.build_and_screen(tested)
            best = max((row["t"] for row in screened["rows"] if row["t"] is not None), default=None)
            shown = "none" if best is None else f"{best:+.2f}"
            self.say(line + f" -> PROMOTED; strategy t {shown} against {screened['hurdle']:.2f}, {'PASSED' if screened['passed'] else 'did not pass'}")
            tested["screen"] = screened
        else:
            self.say(line)
        return tested

    @staticmethod
    def _line(tested: dict) -> str:
        hypothesis, pooled = tested["hypothesis"], tested["result"]["pooled"]
        side = "with" if hypothesis["follow"] else "against"
        if not pooled["events"]:
            return f"{tested['id']} [{hypothesis['source']}] {hypothesis['timeframe']} {hypothesis['hold']}m {side} {hypothesis['expression']}: no signals"
        net_t = "none" if pooled["net_t"] is None else f"{pooled['net_t']:+.2f}"
        return (f"{tested['id']} [{hypothesis['source']}] {hypothesis['timeframe']} {hypothesis['hold']}m {side} {hypothesis['expression']}: "
                f"{pooled['events']} signals, {pooled['gross_pips']:+.2f} pips before costs, {pooled['net_pips']:+.2f} after (t {net_t}): {tested['verdict']['status']}")

    # ----- what the model is told ---------------------------------------------

    def memory_summary(self) -> dict:
        rows = [row for row in self.memory.hypotheses() if row["summary"] and row["summary"].get("events")]

        def brief(row: dict) -> dict:
            summary = row["summary"]
            return {"id": row["id"], "expression": summary["expression"], "timeframe": summary["timeframe"], "hold": summary["hold"], "direction": "follow" if summary["follow"] else "fade",
                    "pips_before_costs": summary.get("gross_pips"), "pips_after_costs": summary.get("net_pips"), "t_after_costs": summary.get("net_t"), "status": row["status"]}

        # A hypothesis with too few signals to judge has a t that means nothing; it is never listed among the strongest.
        ranked = sorted((row for row in rows if row["status"] != "too_little_data"), key=lambda row: -(row["summary"].get("net_t") or -1e9))
        return {
            "hypotheses_tested": len(rows),
            "by_status": self.memory.counts(),
            "everything_tried_so_far": f"{research_count(self.screen_dir):,}",
            "strongest_after_costs": [brief(row) for row in ranked[:8]],
            "latest_failures": [brief(row) for row in rows[-12:] if row["status"] not in ("promoted", "passed_screen")][-8:],
            "already_tested": [f"{row['summary']['expression']} | {row['summary']['timeframe']} | {row['summary']['hold']} | {'follow' if row['summary']['follow'] else 'fade'}" for row in rows[-60:]],
        }

    # ----- the report ---------------------------------------------------------

    def write_report(self, cycle: int, stopped: str | None = None) -> None:
        rows = self.memory.hypotheses()
        tested = [row for row in rows if row["summary"] and "events" in row["summary"]]
        n = research_count(self.screen_dir)
        status = {
            "updated_utc": datetime.now(UTC).isoformat(), "started_utc": self.started.isoformat(), "cycle": cycle, "stopped": stopped,
            "everything_tried_N": n, "luck_hurdle_t": round(luck_hurdle(n), 3), "cost_model": self.context.cost_model,
            "hypotheses_in_memory": len(rows), "tested_this_and_earlier_runs": len(tested), "by_status": self.memory.counts(), "this_run": self.counts,
            "seconds": {name: round(value, 1) for name, value in self.seconds.items()},
        }
        temporary = self.out_dir / (STATUS_NAME + ".tmp")
        temporary.write_text(json.dumps(status, indent=1), encoding="utf-8")
        os.replace(temporary, self.out_dir / STATUS_NAME)

        def number(value, form="+.2f"):
            return "" if value is None else format(value, form)

        def side(summary):
            return "with" if summary["follow"] else "against"

        lines = [
            "# Atlas research engine",
            "",
            f"Updated {status['updated_utc'][:19]} UTC. Started {status['started_utc'][:19]} UTC. Turn {cycle}." + (f" Stopped: {stopped}." if stopped else " Running."),
            "",
            "Research years 2011 to 2023 only. A relationship is a measured mid-price move, not a profit. A strategy result comes from the simulator, after spread, slippage and financing.",
            "",
            "## Where things stand",
            "",
            f"- Everything tried so far (N): **{n:,}**. Luck hurdle: t of **{status['luck_hurdle_t']:.2f}**.",
            f"- Hypotheses tested by the engine: **{len(tested)}**.",
            f"- Promoted to a strategy: **{sum(1 for row in tested if row['status'] in ('promoted', 'failed_screen', 'passed_screen'))}**. Passed the screen: **{sum(1 for row in tested if row['status'] == 'passed_screen')}**.",
            f"- This run: {self.counts['catalog']} from the catalog, {self.counts['model']} from the language model, {self.counts['sampler']} sampled, {self.counts['reversal']} opposite claims, "
            f"{self.counts['ml']} trained models, {self.counts['adopted']} models taken in from training runs; "
            f"skipped {self.counts['skipped_known']} already in memory and {self.counts['skipped_variation']} further variations of a failed shape; {self.counts['model_unusable']} model replies unusable.",
            "",
            "| Verdict | Hypotheses |",
            "|---|---|",
        ]
        verdicts = {}
        for row in tested:
            verdicts[row["status"]] = verdicts.get(row["status"], 0) + 1
        lines += [f"| {name.replace('_', ' ')} | {count} |" for name, count in sorted(verdicts.items(), key=lambda item: -item[1])]

        screened = [row for row in tested if row["summary"].get("screen")]
        lines += ["", "## Strategies built and screened", ""]
        if not screened:
            lines.append("None yet. No relationship has been positive after costs in every period with a t of 2 or more.")
        else:
            lines += ["| Id | Source | Signal | Bars | Hold, min | Side | Trades | R a trade | t | Hurdle | Result |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for row in sorted(screened, key=lambda row: -(row["summary"]["screen"]["best_t"] or -1e9)):
                summary, screen = row["summary"], row["summary"]["screen"]
                result = "**PASSED**" if screen["passed"] else "; ".join(screen["why_not"])[:90]
                lines.append(f"| {row['id']} | {row['source']} | `{summary['expression']}` | {summary['timeframe']} | {summary['hold']} | {side(summary)} | {screen['best_trades']} | "
                             f"{number(screen['best_per_trade_r'], '+.3f')} | {number(screen['best_t'])} | {number(screen['luck_hurdle_t'], '.2f')} | {result} |")

        judged = [row for row in tested if row["status"] != "too_little_data"]
        lines += ["", "## Strongest relationships after costs", "",
                  "Hypotheses with at least 30 signals in every period, best first. None of these is a strategy: the t is of a mid-price move less an estimated cost.", "",
                  "| Id | Source | Signal | Bars | Hold, min | Side | Signals | Pips before costs | Cost | After | t after | Verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in sorted(judged, key=lambda row: -(row["summary"].get("net_t") or -1e9))[:20]:
            summary = row["summary"]
            lines.append(f"| {row['id']} | {row['source']} | `{summary['expression']}` | {summary['timeframe']} | {summary['hold']} | {side(summary)} | {summary['events']} | "
                         f"{number(summary.get('gross_pips'))} | {number(summary.get('cost_pips'), '.2f')} | {number(summary.get('net_pips'))} | {number(summary.get('net_t'))} | {row['status'].replace('_', ' ')} |")

        lines += ["", "## By horizon", "", "| Category | Tested | Promoted | Passed | Best t after costs | Largest move before costs, pips |", "|---|---|---|---|---|---|"]
        for name in ("intraday", "short_swing", "swing", "extended_swing"):
            part = [row for row in tested if row["category"] == name]
            enough = [row for row in part if row["status"] != "too_little_data"]
            best = max((row["summary"].get("net_t") for row in enough if row["summary"].get("net_t") is not None), default=None)
            move = max((abs(row["summary"]["gross_pips"]) for row in enough if row["summary"].get("gross_pips") is not None), default=None)
            lines.append(f"| {name.replace('_', ' ')} | {len(part)} | {sum(1 for row in part if row['status'] in ('promoted', 'failed_screen', 'passed_screen'))} | "
                         f"{sum(1 for row in part if row['status'] == 'passed_screen')} | {number(best)} | {number(move, '.1f')} |")

        trained = [row for row in tested if row["source"].startswith("ml_")]
        lines += ["", "## Machine learning", ""]
        if not trained:
            lines.append("No model has been trained yet. Models are trained one at a time once the written catalog is done.")
        else:
            def searched(row) -> str:
                definition = row.get("definition") or {}
                if definition.get("kind") == "model_ensemble":
                    return f"{len(definition['members'])} models averaged"
                if definition.get("kind") == "searched_walk_forward_model":
                    return f"{len(definition['search']['settings'])} settings compared"
                if definition.get("kind") == decisions.KIND:
                    return "fixed settings, refit every January, forecast against cost"
                return "fixed settings" if definition.get("limits") else "fixed settings, first version without limits on outliers"

            lines += ["Walk-forward: every month a model is judged on is one it had not trained on. Prediction against outcome is the rank correlation between the two; near zero means the model found nothing.",
                      "",
                      "Objective: `move` is the size of the move over the hold, `direction` whether it is up, `outcome` the buy result less the sell result of one fixed exit. "
                      "Where settings were compared, the comparison was made inside each training window and every setting is counted in N.",
                      "",
                      f"'Refit every January, forecast against cost' (V2.0.20): the model is fitted again for each calendar year, and it is traded only on bars that close from "
                      f"{decisions.FIRST_HOUR:02d}:00 to {decisions.LAST_HOUR:02d}:59 UTC where its forecast in pips is at least the spread quoted at the bar plus {decisions.SLIPPAGE_PIPS:g}. "
                      "Its rank correlation is measured on those bars only.",
                      "",
                      "The models marked 'first version without limits on outliers' were trained before the label and the features were held inside the 1st and 99th percentile of the training rows. "
                      "The ridge models on hourly bars among them were fitted to a few bars with almost no range and say nothing; every model was trained again with the limits.",
                      "", "| Model | Models | Promoted | Passed | Best t after costs | Largest rank correlation in any period |", "|---|---|---|---|---|---|"]
            by_family: dict = {}
            for row in trained:
                by_family.setdefault(row["source"][3:], []).append(row)
            for name, part in by_family.items():
                best = max((row["summary"].get("net_t") for row in part if row["status"] != "too_little_data" and row["summary"].get("net_t") is not None), default=None)
                match = max((value for row in part for value in (row["summary"].get("information") or {}).values() if value is not None), default=None)
                lines.append(f"| {name} | {len(part)} | {sum(1 for row in part if row['status'] in ('promoted', 'failed_screen', 'passed_screen'))} | "
                             f"{sum(1 for row in part if row['status'] == 'passed_screen')} | {number(best)} | {number(match, '+.3f')} |")
            shown = sorted(trained, key=lambda row: -(row["summary"].get("net_t") if row["status"] != "too_little_data" and row["summary"].get("net_t") is not None else -1e9))[:40]
            lines += ["", f"The {len(shown)} models closest to paying their costs, of {len(trained)}:" if len(trained) > len(shown) else "Every model, best first:", "",
                      "| Id | Model | Bars | Hold, min | Objective | Search | Prediction against outcome, by period | Signals | Pips before costs | Cost | After | t after | Verdict |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for row in shown:
                summary = row["summary"]
                found = ", ".join(f"{name[1:]} {number(value, '+.3f') or 'none'}" for name, value in (summary.get("information") or {}).items())
                lines.append(f"| {row['id']} | {row['source'][3:]} | {summary['timeframe']} | {summary['hold']} | {summary.get('objective', 'move')} | {searched(row)} | {found} | {summary['events']} | "
                             f"{number(summary.get('gross_pips'))} | {number(summary.get('cost_pips'), '.2f')} | {number(summary.get('net_pips'))} | {number(summary.get('net_t'))} | {row['status'].replace('_', ' ')} |")
            if any((row["summary"] or {}).get("bundle") for row in trained):
                lines += ["", "A model where settings were compared or models averaged came from a training run's bundle, made on Colab or on this computer. Its signal was tested here, "
                          "on this computer's candles and costs. This process did not train it, so a strategy built on it that passes the screen is provisional until the model has been "
                          "trained again on this computer from the same definition."]
        if self.refused:
            lines += ["", "Not taken in from `research/ml_inbox`, and why:", ""] + [f"- `{name}`: {reason}" for name, reason in sorted(self.refused.items())]

        proposals = [row for row in tested if row["source"] == "model"][-10:]
        if proposals:
            lines += ["", "## Latest hypotheses from the model", ""]
            for row in proposals:
                summary = row["summary"]
                lines.append(f"- **{row['id']}** `{summary['expression']}` on {summary['timeframe']}, {summary['hold']} minutes, {side(summary)}: {row['statement']} *{row['rationale']}* "
                             f"Result: {number(summary.get('net_pips'))} pips after costs, t {number(summary.get('net_t'))}, {row['status'].replace('_', ' ')}.")

        lines += ["", "## Time spent this run", "",
                  f"Relationship tests {self.seconds['relationship']:.0f} s, simulation and screening {self.seconds['screen']:.0f} s, waiting for the language model {self.seconds['model']:.0f} s, "
                  f"training models {self.seconds['training']:.0f} s.",
                  "", f"Files: `{self.memory_dir.as_posix()}/memory.sqlite` and `memory.jsonl` (every hypothesis), `{self.screen_dir.as_posix()}/experiments.jsonl` (every counted test), "
                  f"`{self.screen_dir.as_posix()}/engine/` (strategy reports). To stop: create `{(self.out_dir / STOP_FILE).as_posix()}`.", ""]
        temporary = self.out_dir / (REPORT_NAME + ".tmp")
        temporary.write_text("\n".join(lines), encoding="utf-8")
        os.replace(temporary, self.out_dir / REPORT_NAME)


def _interleave(entries: list) -> list:
    """The catalog with the four horizon categories taking turns, so that no horizon waits for another to finish."""
    queues: dict = {}
    for entry in entries:
        queues.setdefault(sources.category(entry["hold"]), []).append(entry)
    order = [queues.get(name, []) for name in ("extended_swing", "swing", "short_swing", "intraday")]
    out = []
    while any(order):
        for queue in order:
            if queue:
                out.append(queue.pop(0))
    return out


def history_loader(parquet_root: Path):
    """A function giving, for a timeframe, the long history a model trains on: its bars with the other two pairs attached, and the M5 tape for labels.

    Pre-2024 candles from the training start on. The label tape carries no financing: a label is a mid move.
    """
    from atlas.local_research.discovery import attach_cross_market, load_discovery_tape

    parquet_root = Path(parquet_root)
    cache: dict = {}

    def load(timeframe: str) -> tuple:
        if "tape" not in cache:
            cache["tape"] = build_move_tape(load_discovery_tape(parquet_root, "EUR_USD", "M5", start_year=learning.TRAIN_START_YEAR - 1), None)
        first = None if timeframe == "D" else learning.TRAIN_START_YEAR - 2
        base = attach_cross_market(load_discovery_tape(parquet_root, "EUR_USD", timeframe, start_year=first), load_discovery_tape(parquet_root, "GBP_USD", timeframe, start_year=first),
                                   load_discovery_tape(parquet_root, "EUR_GBP", timeframe, start_year=first))
        return base, cache["tape"]

    return load


def run_engine(parquet_root: Path | None, *, screen_dir: Path = SCREEN_DIR, memory_dir: Path = MEMORY_DIR, out_dir: Path = DEFAULT_DIR, minutes: float | None = None,
               max_turns: int | None = None, transport=None, context: DiscoveryContext | None = None, tape: MoveTape | None = None, pace: float = MIN_SECONDS_PER_TURN,
               import_legacy: bool = True, history=None, use_ml: bool = True, device: str = "cuda", train_start=None, inbox: Path | None = None, say=None) -> dict:
    """Run the research loop until the stop file, the time limit or `max_turns`.

    `transport(prompt, seed)` returns the model's reply; None means no model.
    `context` and `tape` are given by tests; otherwise the pre-2024 EUR_USD candles of the snapshot are loaded.
    `history(timeframe)` gives the bars and the label tape a model is trained on; without it no model is trained.
    `inbox` is the folder training runs' bundles are copied into (V2.0.18). A model waiting there is taken in before anything else is
    proposed, one a turn, by this process, which is the one writer of research memory.
    """
    say = say if say is not None else (lambda line: print(f"{datetime.now(UTC).strftime('%H:%M:%S')}Z {line}", flush=True))
    out_dir = Path(out_dir)
    if context is None:
        from atlas.atlas_core.policy import discovery_financing
        from atlas.local_research.discovery import load_discovery_tape

        financing = discovery_financing()
        say(f"loading 2010-2023 EUR_USD candles for {', '.join(SIGNAL_TIMEFRAMES)}")
        context = DiscoveryContext.from_snapshot(Path(parquet_root), timeframes=SIGNAL_TIMEFRAMES, folds=SCREEN_FOLDS, financing=financing)
        tape = build_move_tape(load_discovery_tape(Path(parquet_root), "EUR_USD", "M5", start_year=SCREEN_FOLDS[0].test_start.year - 1), financing)
        if history is None and use_ml:
            history = history_loader(Path(parquet_root))
    if tape is None:
        raise ValueError("a context needs its move tape")
    engine = Engine(context, tape, screen_dir=screen_dir, memory_dir=memory_dir, out_dir=out_dir, say=say)
    if import_legacy:
        added = import_idea_reports(engine.memory, engine.screen_dir)
        if added:
            say(f"entered {added} ideas screened before research memory existed")
    stop = out_dir / STOP_FILE
    deadline = None if minutes is None else time.monotonic() + float(minutes) * 60
    queue = [entry for entry in _interleave(sources.catalog()) if not engine.memory.knows(sources.definition(entry))]
    # Models to train, one every ML_EVERY turns once the catalog is done: each timeframe and hold of the plan, the simple model before the complex one.
    # After them the decision models of V2.0.20, in the same order.
    training = [] if history is None or not use_ml else [
        ("model", kind, timeframe, hold) for timeframe, hold in learning.PLAN for kind in learning.MODELS
        if timeframe in context.signals and not engine.memory.knows(learning.model_definition(kind, timeframe, hold, context.folds))
    ] + [
        ("decision", kind, timeframe, hold) for timeframe, hold in decisions.PLAN for kind in learning.MODELS
        if timeframe in context.signals and not engine.memory.knows(decisions.definition(kind, timeframe, hold, context.folds))
    ]
    say(f"{len(queue)} catalog hypotheses to test, {len(training)} models to train; N is {research_count(engine.screen_dir):,}; language model {'on' if transport is not None else 'off'}")
    arrivals = None
    if inbox is not None:
        arrivals = bundles.Inbox(inbox)
        engine.refused = arrivals.refused
    turn = 0
    misses = 0
    stopped = "nothing_left"
    engine.write_report(turn)
    while True:
        if stop.exists():
            stopped = "stop_file"
            break
        if deadline is not None and time.monotonic() >= deadline:
            stopped = "deadline"
            break
        if max_turns is not None and turn >= max_turns:
            stopped = "max_turns"
            break
        waiting = arrivals.next(engine.memory.knows) if arrivals is not None else None
        if waiting is not None:
            # A model of a training run's bundle: checked, counted and judged like one trained here. It is not paced: the look has already happened.
            folder, manifest, record = waiting
            try:
                engine.adopt(folder, manifest, record)
            except bundles.BundleRefused as exc:
                arrivals.refuse(folder, record, str(exc))
                say(f"bundle {folder.name}: model {record.get('id')} refused: {exc}")
            except Exception:
                engine.counts["errors"] += 1
                arrivals.refuse(folder, record, "an error while it was taken in; see the engine's log")
                say(f"turn {turn}: taking in model {record.get('id')} of bundle {folder.name} failed:")
                traceback.print_exc()
            turn += 1
            engine.write_report(turn)
            continue
        began = time.monotonic()
        if training and not queue and turn % ML_EVERY == 0:
            form, kind, timeframe, hold = training.pop(0)
            try:
                base, label_tape = history(timeframe)
                train = engine.learn_decision if form == "decision" else engine.learn
                train(kind, timeframe, hold, base, label_tape, device=device, train_start=train_start)
            except Exception:
                engine.counts["errors"] += 1
                say(f"turn {turn}: training the {kind} {'decision model' if form == 'decision' else 'model'} for {timeframe} {hold}m failed:")
                traceback.print_exc()
            turn += 1
            engine.write_report(turn)
            continue
        hypothesis = None
        ask_model = transport is not None and misses < MODEL_PATIENCE and (not queue or turn % MODEL_EVERY == MODEL_EVERY - 1) and not (not queue and turn % SAMPLE_EVERY == SAMPLE_EVERY - 1)
        if ask_model:
            started = time.perf_counter()
            try:
                hypothesis = sources.parse_reply(transport(sources.prompt(engine.memory_summary()), SEED * 100003 + turn))
            except Exception as exc:  # the model being down must not stop research
                say(f"model unavailable ({exc.__class__.__name__}); going on without it for now")
                misses = MODEL_PATIENCE
            engine.seconds["model"] += time.perf_counter() - started
            if hypothesis is None:
                engine.counts["model_unusable"] += 1
                misses += 1
            else:
                misses = 0
        if hypothesis is None and queue:
            hypothesis = queue.pop(0)
        if hypothesis is None:
            hypothesis = sources.sampled(SEED * 7919 + turn)
            if misses >= MODEL_PATIENCE and turn % 20 == 0:
                misses = 0  # try the model again now and then
        try:
            done = engine.investigate(hypothesis)
        except Exception:
            engine.counts["errors"] += 1
            say(f"turn {turn} failed on {hypothesis.get('expression')}:")
            traceback.print_exc()
            done = None
        turn += 1
        if done is not None or turn % 25 == 0:
            engine.write_report(turn)
        if not queue and done is not None:
            # Past the catalog the pace is deliberate: every test raises the hurdle for all the others.
            wait = pace - (time.monotonic() - began)
            while wait > 0 and not stop.exists():
                time.sleep(min(wait, 1.0))
                wait = pace - (time.monotonic() - began)
    engine.write_report(turn, stopped)
    summary = {"stopped": stopped, "turns": turn, "this_run": engine.counts, "everything_tried_N": research_count(engine.screen_dir), "by_status": engine.memory.counts()}
    say(json.dumps(summary))
    engine.memory.close()
    return summary
