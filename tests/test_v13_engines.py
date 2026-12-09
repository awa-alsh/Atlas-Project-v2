"""V1.3: signal fixes, the evaluation path, ML labels, the Colab launcher and the report page.

Synthetic tapes only. Nothing here reads the data snapshot.
"""

from __future__ import annotations

import json
import random
import zipfile
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atlas.atlas_core.interfaces import OrderIntent
from atlas.atlas_core.labels import LabelSpec, TemplateMismatch, assert_orders_match_labels, template_outcomes, training_mask
from atlas.atlas_core.metrics import INSUFFICIENT_EVIDENCE, OBJECTIVE_ID, QUALIFIED, UNQUALIFIED, discovery_score
from atlas.atlas_core.policy import DISCOVERY_CONFIG, cost_model_id
from atlas.atlas_core.rewards import MODEL_TEMPLATE, execution_template, template_for_model
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.stops import price_ticks
from atlas.atlas_core.timealign import ns
from atlas.atlas_core.version import NO_QUALIFIED_MODEL
from atlas.execution import SimConfig, simulate
from atlas.local_research.dsl import apply_direction_mode, signal_directions
from atlas.local_research.evaluate import DiscoveryContext, make_candidate

ROOT = Path(__file__).resolve().parents[1]
UTC = timezone.utc
M5 = timedelta(minutes=5)


def _dt(*parts) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def _tape(seed: int, bars: int, start: datetime, step: timedelta = M5) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    price = Decimal("1.13000")
    tick = Decimal("0.00001")
    for index in range(bars):
        opened = price
        moves = [opened]
        for _ in range(4):
            price += tick * rng.randint(-12, 12)
            moves.append(price)
        spread = tick * rng.choice([11, 12, 13, 14, 20])
        rows.append({
            "open_time": start + index * step, "close_time": start + (index + 1) * step,
            "bid_o": float(opened), "bid_h": float(max(moves)), "bid_l": float(min(moves)), "bid_c": float(price),
            "ask_o": float(opened + spread), "ask_h": float(max(moves) + spread), "ask_l": float(min(moves) + spread), "ask_c": float(price + spread),
            "complete": True,
        })
    frame = pd.DataFrame(rows)
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame["close_time"] = pd.to_datetime(frame["close_time"], utc=True)
    return frame


def _hourly(tape: pd.DataFrame) -> pd.DataFrame:
    """H1 candles built from twelve M5 candles each."""
    groups = tape.groupby(np.arange(len(tape)) // 12)
    return pd.DataFrame({
        "open_time": groups["open_time"].first(), "close_time": groups["close_time"].last(),
        "bid_o": groups["bid_o"].first(), "bid_h": groups["bid_h"].max(), "bid_l": groups["bid_l"].min(), "bid_c": groups["bid_c"].last(),
        "ask_o": groups["ask_o"].first(), "ask_h": groups["ask_h"].max(), "ask_l": groups["ask_l"].min(), "ask_c": groups["ask_c"].last(),
        "complete": True,
    }).reset_index(drop=True)


def _m1_of(tape: pd.DataFrame):
    """An M1 index that agrees with the M5 tape: the low is printed in minute 2, the high in minute 3."""
    times, lows, highs = [], [], []
    for row in tape.itertuples(index=False):
        for minute in range(5):
            times.append(ns((row.open_time + timedelta(minutes=minute)).to_pydatetime()))
            lows.append(row.bid_l if minute == 2 else row.bid_o)
            highs.append(row.ask_h if minute == 3 else row.ask_o)
    return np.asarray(times, dtype=np.int64), price_ticks(lows), price_ticks(highs)


FOLDS = (
    Fold("fa", _dt(2019, 3, 3, 23, 59, 59), _dt(2019, 3, 4), _dt(2019, 3, 8, 23, 59, 59)),
    Fold("fb", _dt(2019, 3, 10, 23, 59, 59), _dt(2019, 3, 11), _dt(2019, 3, 15, 23, 59, 59)),
    Fold("fc", _dt(2019, 3, 17, 23, 59, 59), _dt(2019, 3, 18), _dt(2019, 3, 22, 23, 59, 59)),
)


@pytest.fixture(scope="module")
def context():
    tape = _tape(21, 33 * 288, _dt(2019, 2, 25))
    return DiscoveryContext({"M5": tape, "H1": _hourly(tape)}, tape, m1=_m1_of(tape), folds=FOLDS)


# ----- signals ---------------------------------------------------------------


def test_time_of_day_trades_on_a_discovery_frame():
    # Discovery frames carry close_time, not decision_time. The family used to return no signal on them.
    tape = _tape(1, 3 * 288, _dt(2019, 3, 4))
    directions = signal_directions("time_of_day", {"hour": 13}, tape)
    hours = tape["close_time"].dt.hour.to_numpy()
    assert np.count_nonzero(directions) > 20
    assert set(hours[directions != 0]) == {13}
    renamed = tape.rename(columns={"close_time": "decision_time"}).assign(close_time=tape["close_time"])
    assert np.array_equal(signal_directions("time_of_day", {"hour": 13}, renamed), directions)


def test_smt_lookback_is_a_real_parameter_and_the_fast_path_is_exact():
    from atlas.atlas_core.features import range_break_smt, range_break_smt_fast

    rng = np.random.default_rng(0)
    count = 1500
    low_a = np.round(1.1 + np.cumsum(rng.normal(0, 1e-4, count)), 4)
    low_b = np.round(1.3 + np.cumsum(rng.normal(0, 1e-4, count)), 4)
    high_a = low_a + np.round(rng.uniform(0, 5e-4, count), 4)
    high_b = low_b + np.round(rng.uniform(0, 5e-4, count), 4)
    for series in (low_a, low_b, high_a, high_b):
        series[rng.integers(0, count, 12)] = np.nan
    for lookback in (1, 2, 5, 13):
        slow = range_break_smt(low_a, low_b, high_a, high_b, lookback)
        fast = range_break_smt_fast(low_a, low_b, high_a, high_b, lookback)
        for column in slow.columns:
            assert np.array_equal(slow[column].to_numpy(dtype=float), fast[column].to_numpy(dtype=float), equal_nan=True), (lookback, column)

    tape = _tape(2, 600, _dt(2019, 3, 4))
    other = _tape(3, 600, _dt(2019, 3, 4))
    frame = tape.assign(gu_low=other["bid_l"], gu_high=other["bid_h"])
    short_window = signal_directions("smt", {"lookback": 2}, frame)
    long_window = signal_directions("smt", {"lookback": 20}, frame)
    assert np.count_nonzero(short_window) > np.count_nonzero(long_window) > 0
    assert not np.array_equal(short_window, long_window)
    # Without the second market there is no SMT signal, and no error.
    assert not signal_directions("smt", {"lookback": 5}, tape).any()


def test_wilder_rsi_fast_path_matches_the_python_recursion():
    from atlas.local_research.operators import wilder_rsi

    rng = np.random.default_rng(4)
    close = 1.1 + np.cumsum(rng.normal(0, 1e-4, 5000))
    for period in (2, 7, 14, 20):
        assert np.array_equal(wilder_rsi(close, period), wilder_rsi(close, period, reference=True), equal_nan=True)
    assert np.isnan(wilder_rsi(close[:5], 14)).all()


def test_direction_mode_drops_one_side():
    directions = np.array([1, -1, 0, 1, -1])
    assert apply_direction_mode(directions, "both").tolist() == [1, -1, 0, 1, -1]
    assert apply_direction_mode(directions, "long").tolist() == [1, 0, 0, 1, 0]
    assert apply_direction_mode(directions, "short").tolist() == [0, -1, 0, 0, -1]
    assert directions.tolist() == [1, -1, 0, 1, -1]


def test_triangle_residual_is_built_from_mid_closes():
    from atlas.local_research.discovery import attach_cross_market

    times = [_dt(2019, 3, 4, 10) + index * M5 for index in range(6)]

    def frame(mid: float, spread: float) -> pd.DataFrame:
        return pd.DataFrame({
            "open_time": pd.to_datetime(times, utc=True), "close_time": pd.to_datetime([stamp + M5 for stamp in times], utc=True),
            "bid_o": mid - spread / 2, "bid_h": mid - spread / 2, "bid_l": mid - spread / 2, "bid_c": mid - spread / 2,
            "ask_o": mid + spread / 2, "ask_h": mid + spread / 2, "ask_l": mid + spread / 2, "ask_c": mid + spread / 2,
            "complete": True,
        })

    # 1.2500 * 0.9000 = 1.1250: the three mids are consistent, whatever the spreads are.
    joined = attach_cross_market(frame(1.1250, 0.00014), frame(1.2500, 0.00020), frame(0.9000, 0.00016))
    assert np.abs(joined["triangle_residual"].to_numpy()).max() < 1e-12
    assert joined["gu_mid"].iloc[0] == pytest.approx(1.2500) and joined["eg_mid"].iloc[0] == pytest.approx(0.9000)
    # Bid closes in place of mids would have left a spread-sized bias in every bar.
    biased = np.log(1.1250) - np.log(1.2500 - 0.00010) - np.log(0.9000 - 0.00008)
    assert biased > 1e-4
    assert not signal_directions("triangle", {"lag": 0, "threshold": 5}, joined).any()


# ----- evaluation path -------------------------------------------------------


def test_evaluate_scores_a_candidate_from_simulator_output(context):
    candidate = make_candidate("candle_stats", "M5", {"lookback": 1}, None, stop_pips=5, reward_risk="1.5", hold=30)
    payload = context.evaluate(candidate, keep_trades=True)
    assert payload["objective"] == OBJECTIVE_ID and payload["cost_model"] == cost_model_id(DISCOVERY_CONFIG)
    assert payload["slice"] == "general" and payload["timeframe"] == "M5" and payload["execution_timeframe"] == "M5"
    assert payload["status"] in (QUALIFIED, UNQUALIFIED) and payload["stopped_at"] is None
    assert [fold["fold_id"] for fold in payload["folds"]] == ["fa", "fb", "fc"]
    assert all(fold["closed_trades"] >= 21 for fold in payload["folds"])
    assert payload["closed_trades"] == len(payload["trades"]) == sum(fold["closed_trades"] for fold in payload["folds"])
    # The score is the compounded eligible-month return of the three windows, nothing else.
    pooled = [value for fold in payload["folds"] for value in fold["monthly_returns"]]
    assert len(pooled) == 3 and payload["eligible_months"] == 3
    assert payload["score"] == pytest.approx(discovery_score(pooled), abs=1e-15)
    for fold in payload["folds"]:
        assert fold["eligible_months"] == ["2019-03"]
        assert fold["monthly_returns"][0] == pytest.approx(float(Decimal(fold["final_equity"]) / Decimal("10000") - 1), abs=1e-12)
    assert payload["years"] == [2019]
    # Stop, target and hold of every trade are the candidate's.
    assert payload["stop"] == "0.0005" and payload["target"] == "0.00075"
    for trade in payload["trades"]:
        distance = abs(Decimal(trade["entry_price"]) - Decimal(trade["stop_price"]))
        assert distance == Decimal("0.0005")
        assert abs(Decimal(trade["target_price"]) - Decimal(trade["entry_price"])) == Decimal("0.00075")
    # The M1 index agrees with the tape, so every booked stop is confirmed and nothing is unresolved.
    stops = sum(fold["exits"].get("stop", 0) + fold["exits"].get("gap_stop", 0) for fold in payload["folds"])
    assert payload["m1"]["unresolved"] == 0 and payload["m1"]["unconfirmed_stops"] == 0
    assert payload["m1"]["confirmed_stops"] == stops > 0
    assert payload["m1"]["trades"] == payload["closed_trades"]

    again = context.evaluate(candidate)
    for key in ("score", "status", "max_drawdown", "closed_trades", "reasons", "candidate_hash"):
        assert again[key] == payload[key]
    # The same book with the 8% entry halt on is the same book whenever the path stayed inside 8%.
    halted = context.variant(config=SimConfig()).evaluate(candidate)
    if payload["max_drawdown"] < 0.08:
        assert halted["score"] == payload["score"] and halted["closed_trades"] == payload["closed_trades"]
    else:
        assert halted["closed_trades"] <= payload["closed_trades"]
    # A cheaper cost model gives a different, better number under a different cost model id.
    free = context.variant(config=SimConfig(max_drawdown=Decimal("1"), slippage_pips=Decimal("0")))
    assert free.cost_model != context.cost_model
    assert free.evaluate(candidate)["score"] > payload["score"]


def test_a_thin_book_stops_at_the_evidence_floor_with_no_score(context):
    candidate = make_candidate("time_of_day", "M5", {"hour": 3}, None, stop_pips=30, reward_risk="2.0", hold=5760)
    payload = context.evaluate(candidate)
    assert payload["status"] == INSUFFICIENT_EVIDENCE
    assert payload["score"] is None and payload["selection_score"] is None and payload["qualified"] is False
    assert payload["stopped_at"] == "fa" and len(payload["folds"]) == 1
    assert 0 < payload["folds"][0]["closed_trades"] < 10
    assert "trades_per_year:2019" in payload["reasons"]


def test_month_slice_only_decides_orders_in_its_month(context):
    march = make_candidate("candle_stats", "M5", {"lookback": 1}, {"month": 3}, stop_pips=10, reward_risk="1.5", hold=30)
    april = make_candidate("candle_stats", "M5", {"lookback": 1}, {"month": 4}, stop_pips=10, reward_risk="1.5", hold=30)
    assert context.evaluate(march)["closed_trades"] > 60
    payload = context.evaluate(april)
    assert payload["closed_trades"] == 0 and payload["status"] == INSUFFICIENT_EVIDENCE and payload["score"] is None
    assert march["candidate_hash"] != april["candidate_hash"]


def test_higher_timeframe_signals_fill_on_the_m5_tape_and_are_causal(context):
    hourly = make_candidate("ma_trend", "H1", {"fast": 3, "slow": 10}, None, stop_pips=15, reward_risk="1.5", hold=60)
    five = make_candidate("ma_trend", "M5", {"fast": 3, "slow": 10}, None, stop_pips=15, reward_risk="1.5", hold=60)
    assert hourly["candidate_hash"] != five["candidate_hash"]
    payload = context.evaluate(hourly, keep_trades=True)
    trades = pd.DataFrame(payload["trades"])
    entries = pd.to_datetime(trades["entry"])
    assert len(trades) > 60
    # An H1 bar closes on the hour. The order is filled at the M5 bar that opens at that close.
    assert (entries.dt.minute == 0).all()
    assert payload["m1"]["unresolved"] == 0

    # Change every H1 bar after the cut. Orders decided before it must not move.
    cut = pd.Timestamp("2019-03-13 00:00", tz="UTC")
    frame = context.signals["H1"].frame.copy()
    late = frame["close_time"] > cut
    for column in ("bid_o", "bid_h", "bid_l", "bid_c", "ask_o", "ask_h", "ask_l", "ask_c"):
        frame.loc[late, column] = frame.loc[late, column] * 1.01
    execution = pd.concat(context.execution_frames).drop_duplicates("open_time").sort_values("open_time")
    changed = DiscoveryContext({"H1": frame}, execution, m1=context.m1, folds=FOLDS)
    other = pd.DataFrame(changed.evaluate(hourly, keep_trades=True)["trades"])
    before = trades[entries <= cut].reset_index(drop=True)
    assert before.equals(other[pd.to_datetime(other["entry"]) <= cut].reset_index(drop=True))
    assert not trades.equals(other)


# ----- ML labels -------------------------------------------------------------


def test_labels_resolve_exactly_like_simulated_trades():
    tape = _tape(8, 700, _dt(2019, 3, 4))
    spec = LabelSpec(Decimal("0.0004"), Decimal("0.0006"), 60, Decimal("0.1"))
    outcome = template_outcomes(tape, spec)
    config = SimConfig(slippage_pips=Decimal("0.1"), financing_long_annual=Decimal("0"), financing_short_annual=Decimal("0"), max_drawdown=Decimal("1"))
    reasons = set()
    for index in random.Random(2).sample(range(0, 650), 70):
        decision = tape["close_time"].iloc[index].to_pydatetime()
        ends = []
        for direction, column in ((1, "long_r"), (-1, "short_r")):
            intent = OrderIntent(decision, "EUR_USD", direction, spec.stop, spec.target, timedelta(minutes=60), "label", "m", "M5")
            trade = simulate(tape, [intent], config).trades[0]
            reasons.add(trade.exit_reason)
            assert outcome[column][index] == pytest.approx(float(direction * (trade.exit_price - trade.entry_price) / spec.stop), abs=1e-12)
            ends.append(ns(trade.exit_bar_close if trade.exit_reason in ("stop", "gap_stop", "target") else trade.exit_time))
        assert int(outcome["label_end_ns"][index]) == max(ends)
        assert int(outcome["decision_ns"][index]) == ns(decision)
    assert reasons >= {"stop", "target", "time"}
    # The last bars cannot be resolved inside the tape, so they have no label.
    assert np.isnan(outcome["long_r"][-1]) and outcome["label_end_ns"][-1] == -1


def test_orders_carry_the_exit_the_labels_were_built_from(monkeypatch, tmp_path):
    from atlas.ml_research import runner

    times = [_dt(2019, 3, 4, 10) + index * timedelta(hours=2) for index in range(4)]
    for name in runner.MODEL_NAMES:
        template = template_for_model(name)
        assert template["id"] == MODEL_TEMPLATE[name]
        spec = LabelSpec.from_template(template, DISCOVERY_CONFIG.slippage_pips)
        intents = runner.model_orders([1, -1, 0, 1], times, template, strategy_id="x", model_name=name)
        assert len(intents) == 3
        for intent in intents:
            assert intent.stop_distance == spec.stop == Decimal(template["stop"])
            assert intent.target_distance == spec.target == Decimal(template["target"])
            assert intent.max_holding == timedelta(minutes=spec.hold_minutes) == timedelta(minutes=template["hold_minutes"])
        assert_orders_match_labels(spec, intents)
        # Trained on this target, ordered at a wider one: refused.
        wider = dict(template, target=format(Decimal(template["target"]) + Decimal("0.0005"), "f"))
        with pytest.raises(TemplateMismatch):
            assert_orders_match_labels(spec, runner.model_orders([1], times[:1], wider, strategy_id="x", model_name=name))
        with pytest.raises(TemplateMismatch):
            assert_orders_match_labels(spec, runner.model_orders([1], times[:1], dict(template, stop="0.0012"), strategy_id="x", model_name=name))
        with pytest.raises(TemplateMismatch):
            assert_orders_match_labels(spec, runner.model_orders([1], times[:1], dict(template, hold_minutes=120), strategy_id="x", model_name=name))
    with pytest.raises(TemplateMismatch):
        LabelSpec.from_template(execution_template(10, "1.5"))  # no hold: not a complete label definition

    # Inside the runner the guard sits between the model and the simulator.
    tape = pd.concat([_tape(5, 400, _dt(2016, 6, 1)), _tape(6, 400, _dt(2017, 3, 1))], ignore_index=True)
    real = runner.model_orders

    def drifted(directions, decision_times, template, **kwargs):
        return real(directions, decision_times, dict(template, target="0.0099"), **kwargs)

    monkeypatch.setattr(runner, "model_orders", drifted)
    monkeypatch.setattr(runner, "MODEL_NAMES", ("ridge",))
    monkeypatch.setattr(runner, "calibrate_side_threshold", lambda *args, **kwargs: 0.0)
    with pytest.raises(TemplateMismatch):
        runner.run_ml_from_tape(tape, tmp_path / "out", minutes=2, resume=False)


def test_labels_that_end_after_the_fold_boundary_are_purged():
    # Friday 30 December 2016 until 22:00, then nothing until Monday 2 January 2017.
    friday = _tape(4, 48, _dt(2016, 12, 30, 18))
    monday = _tape(5, 30, _dt(2017, 1, 2))
    tape = pd.concat([friday, monday], ignore_index=True)
    spec = LabelSpec(Decimal("0.0100"), Decimal("0.0100"), 60, Decimal("0.1"))  # wide exits: every label ends on time
    outcome = template_outcomes(tape, spec)
    train_end = _dt(2016, 12, 31, 23, 59, 59)
    mask = training_mask(outcome["decision_ns"], outcome["label_end_ns"], train_end)

    early = int(np.flatnonzero(tape["close_time"] == pd.Timestamp("2016-12-30 19:00", tz="UTC"))[0])
    late = int(np.flatnonzero(tape["close_time"] == pd.Timestamp("2016-12-30 21:30", tz="UTC"))[0])
    assert outcome["label_end_ns"][early] == ns(_dt(2016, 12, 30, 20, 0)) and mask[early]
    # Decided at 21:30 with a one hour hold. The market closes at 22:00, so the exit is Monday's first bar.
    assert outcome["label_end_ns"][late] == ns(_dt(2017, 1, 2, 0, 0))
    assert ns(_dt(2016, 12, 30, 21, 30)) + 3600 * 10**9 <= ns(train_end)  # the nominal hold alone would have kept it
    assert not mask[late]
    # Nothing decided in 2017, and nothing without a label, is ever a training row.
    assert not mask[len(friday):].any()
    assert not mask[outcome["label_end_ns"] < 0].any()
    assert mask.sum() == int(((outcome["label_end_ns"] >= 0) & (outcome["label_end_ns"] <= ns(train_end))).sum())

    # A label that runs from 2023 into 2024 is purged whatever the fold end is.
    decisions = np.array([ns(_dt(2023, 12, 29, 21, 0)), ns(_dt(2023, 12, 28, 10, 0))], dtype=np.int64)
    ends = np.array([ns(_dt(2024, 1, 2, 0, 0)), ns(_dt(2023, 12, 28, 11, 0))], dtype=np.int64)
    assert training_mask(decisions, ends, _dt(2024, 6, 30)).tolist() == [False, True]


def test_ml_report_uses_the_single_score_and_cannot_qualify_without_m1(tmp_path):
    from atlas.ml_research import runner
    from atlas.ml_research.experiment import load_checkpoint, save_checkpoint

    tape = pd.concat([_tape(5, 400, _dt(2016, 6, 1)), _tape(6, 400, _dt(2017, 3, 1))], ignore_index=True)
    out = tmp_path / "ml"
    out.mkdir()
    # A checkpoint written by the earlier evaluator: a plain list of trial ids.
    save_checkpoint(out / "state.json", {"completed": ["ridge:rr_1_5:f2017_2018"], "evaluator": "1.1.0"})
    report = runner.run_ml_from_tape(tape, out, minutes=2, resume=True)
    kept = list(out.glob("state.before_*.json"))
    assert len(kept) == 1 and load_checkpoint(kept[0])["evaluator"] == "1.1.0"
    state = load_checkpoint(out / "state.json")
    assert state["objective"] == OBJECTIVE_ID and state["cost_model"] == cost_model_id(DISCOVERY_CONFIG)
    assert isinstance(state["completed"], dict) and len(state["completed"]) == 12

    assert report["objective"] == OBJECTIVE_ID and report["hypotheses"] == 4
    assert [row["model"] for row in report["models"]] == list(runner.MODEL_NAMES)
    assert report["selection"] == NO_QUALIFIED_MODEL
    for row in report["models"]:
        assert row["status"] in (INSUFFICIENT_EVIDENCE, UNQUALIFIED)
        assert not row["qualified"] and row["selection_score"] is None
        assert "m1_stop_check_not_run" in row["reasons"]
        assert row["folds"] == ["f2017_2018"]  # the later windows hold no bars on this tape
        assert (row["stop"], row["target"], row["hold_minutes"]) == (template_for_model(row["model"])["stop"], template_for_model(row["model"])["target"], 60)
    assert "raw_rank" not in json.dumps(report)

    # With the M1 index the stop check runs and is recorded.
    with_m1 = runner.run_ml_from_tape(tape, tmp_path / "ml_m1", minutes=2, resume=False, m1=_m1_of(tape))
    for row in with_m1["models"]:
        assert "m1_stop_check_not_run" not in row["reasons"] and row["m1_unresolved"] == 0


# ----- Colab launcher --------------------------------------------------------


def test_copy_reports_progress_and_delivers_every_byte(tmp_path):
    from atlas.ml_research.colab_io import copy_with_progress

    source = tmp_path / "drive" / "atlas_colab_snapshot.zip"
    source.parent.mkdir()
    source.write_bytes(bytes(range(256)) * 14000)  # 3.584 MB
    lines = []
    result = copy_with_progress(source, tmp_path / "local" / "snapshot.zip", chunk_mb=1, every_seconds=0, report=lines.append)
    assert lines[0] == "copy starting: atlas_colab_snapshot.zip is 3.6 MB"
    progress = [line for line in lines if line.startswith("copy ") and " / " in line]
    assert len(progress) == 4  # one line per 1 MB chunk, the first after the first chunk
    assert progress[0].startswith("copy 1.0 / 3.6 MB (29%)") and progress[-1].startswith("copy 3.6 / 3.6 MB (100%)")
    assert lines[-1].startswith("copy finished")
    assert (tmp_path / "local" / "snapshot.zip").read_bytes() == source.read_bytes()
    assert result["bytes"] == source.stat().st_size
    assert not (tmp_path / "local" / "snapshot.zip.part").exists()


def test_unzip_reports_progress_and_refuses_paths_outside_the_destination(tmp_path):
    from atlas.ml_research.colab_io import unzip_with_progress

    archive = tmp_path / "ok.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for index in range(5):
            zipped.writestr(f"data/snapshot/parquet/EUR_USD/M5/2023/0{index + 1}/candles.parquet", b"x")
    lines = []
    assert unzip_with_progress(archive, tmp_path / "out", every=2, report=lines.append)["files"] == 5
    assert lines == ["unzip starting: 5 files", "unzip 1/5", "unzip 2/5", "unzip 4/5", "unzip 5/5"]
    assert (tmp_path / "out" / "data/snapshot/parquet/EUR_USD/M5/2023/03/candles.parquet").exists()
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zipped:
        zipped.writestr("../escaped.txt", b"x")
    with pytest.raises(ValueError):
        unzip_with_progress(bad, tmp_path / "out2", report=lines.append)
    assert not (tmp_path / "escaped.txt").exists()


def test_colab_install_cannot_replace_protected_packages(tmp_path, monkeypatch):
    from atlas.ml_research import colab_io

    assert colab_io.PROTECTED_PACKAGES == ("torch", "pandas", "numba", "pyarrow", "numpy")
    assert colab_io.forbidden_requirements(ROOT / "requirements" / "colab.txt") == []
    constraints = colab_io.write_constraints(tmp_path / "c.txt", {"torch": "2.6.0+cu124", "pandas": "2.2.2", "numba": None, "pyarrow": "18.1.0", "numpy": "2.0.2"})
    assert constraints.read_text(encoding="utf-8").splitlines() == ["numpy==2.0.2", "pandas==2.2.2", "pyarrow==18.1.0", "torch==2.6.0+cu124"]

    calls = []
    info = colab_io.install_requirements(ROOT / "requirements" / "colab.txt", tmp_path / "pins.txt", runner=calls.append)
    command = calls[0]
    assert command[1:5] == ["-m", "pip", "install", "-q"]
    assert command[command.index("-c") + 1] == str(tmp_path / "pins.txt")
    assert not {"--upgrade", "-U", "--force-reinstall"} & set(command)
    pinned = (tmp_path / "pins.txt").read_text(encoding="utf-8")
    for name, version in info["protected"].items():
        if version:
            assert f"{name}=={version}" in pinned

    listing = tmp_path / "bad.txt"
    listing.write_text("lightgbm==4.7.0\npandas>=3\nPyArrow\n", encoding="utf-8")
    assert colab_io.forbidden_requirements(listing) == ["pandas", "pyarrow"]
    with pytest.raises(ValueError):
        colab_io.install_requirements(listing, tmp_path / "pins2.txt", runner=calls.append)
    assert len(calls) == 1

    # If a protected version is different after the install, that is an error, not a note.
    versions = iter([{"pandas": "2.2.2"}, {"pandas": "3.1.2"}])
    monkeypatch.setattr(colab_io, "protected_versions", lambda: next(versions))
    with pytest.raises(RuntimeError):
        colab_io.install_requirements(ROOT / "requirements" / "colab.txt", tmp_path / "pins3.txt", runner=lambda command: None)


def test_notebook_copies_with_progress_before_unzip_and_never_reinstalls_colab_packages():
    notebook = json.loads((ROOT / "notebooks" / "colab_launcher.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    code = "\n".join(cells)
    assert "pip install" not in code and "--upgrade" not in code
    assert "install_requirements('requirements/colab.txt')" in code
    unpack = next(cell for cell in cells if "unzip_with_progress" in cell)
    assert unpack.index("copy_with_progress(archive, local_zip") < unpack.index("unzip_with_progress(local_zip")
    assert "subprocess" not in unpack
    # Colab keeps its own results. It never opens a SQLite ledger and never reads M1 or a later year.
    assert ".sqlite" not in code
    # Spec V2.0.18: the notebook starts the machine learning engine's training run (`research learn`) in place of the legacy
    # baseline runner (`research ml`). As before, it starts no local search and no engine that writes this computer's records.
    assert "research learn" in code and "research local" not in code and "research discover" not in code


# ----- report page -----------------------------------------------------------


def _row(digest, score, slice_key, family, *, qualified=False, status=None):
    if status is None:
        status = INSUFFICIENT_EVIDENCE if score is None else (QUALIFIED if qualified else UNQUALIFIED)
    return {
        "candidate_hash": digest, "objective": OBJECTIVE_ID, "cost_model": "cost-a", "score": score, "status": status, "qualified": qualified,
        "reasons": [] if qualified else ["nonpositive_geo:f2019_2020"], "slice": slice_key, "calendar": {}, "timeframe": "H1", "family": family,
        "params": {"lookback": 12}, "stop_pips": 30, "reward_risk": "2.0", "hold": 480, "direction": "long", "max_drawdown": 0.031,
        "folds": [{"closed_trades": 40}, {"closed_trades": 44}, {"closed_trades": 61}], "m1": {"unresolved": 0}, "origin": "coverage",
    }


def test_report_page_lists_best_so_far_and_leaves_out_books_without_a_score(tmp_path):
    from atlas.local_research.dashboard import load_state, render, summary
    from atlas.local_research.ledger import Ledger

    path = tmp_path / "discovery.sqlite"
    ledger = Ledger(path, evaluator_version="1.3.0", config_hash="c", data_hash="d", seed=17, objective=OBJECTIVE_ID, cost_model="cost-a")
    for row in (
        _row("aaa", -0.004, "month:1", "breakout"),
        _row("bbb", None, "month:1", "smt"),
        _row("ccc", 0.012, "weekday:2", "rsi", qualified=True),
        _row("ddd", 0.0005, "weekday:2", "momentum", qualified=True),
    ):
        ledger.start(row["candidate_hash"], row["family"], row["params"], None, "specialist", 17, slice_key=row["slice"], timeframe=row["timeframe"], origin="coverage")
        ledger.record_scored(row)
        ledger.complete(row["candidate_hash"], row, 0.1)
    ledger.close()
    before = path.stat().st_size

    state = load_state(path)
    assert state["verdicts"] == {INSUFFICIENT_EVIDENCE: 1, QUALIFIED: 2, UNQUALIFIED: 1}
    assert state["best"]["month:1"]["slice"]["score"] == -0.004
    assert state["best"]["weekday:2"]["slice_qualified"]["score"] == 0.012
    assert state["tried"]["month:1"] == {"scored": 1, "all": 2}
    assert [row["candidate_hash"] for row in state["qualified"]] == ["ccc", "ddd"]
    assert state["target"] == 1
    page = render(state)
    assert "-0.00400" in page and "+0.01200" in page
    assert "January" in page and "Wednesday" in page
    assert "smt" not in page  # the empty book is counted, never listed
    assert "raw rank" not in page.lower() and "slice_monthly" not in page
    brief = summary(path)
    assert brief["best_so_far"]["weekday:2"]["best_qualified_hash"] == "ccc" and brief["qualified_at_target"] == 1
    assert path.stat().st_size == before

    # A ledger from the retired objective is not displayed as if it were comparable.
    old = Ledger(tmp_path / "old.sqlite", evaluator_version="1.1.0", config_hash="c", data_hash="d", seed=17)
    old.start("x", "momentum", {"lookback": 2}, None, "specialist", 17)
    old.complete("x", {"raw_rank": -0.003, "slice_monthly": 0.2, "qualified": False}, 0.1)
    old.close()
    assert load_state(tmp_path / "old.sqlite").get("foreign") is True
    assert "earlier objective" in render(load_state(tmp_path / "old.sqlite"))
    assert "No trials yet" in render(load_state(tmp_path / "missing.sqlite"))
