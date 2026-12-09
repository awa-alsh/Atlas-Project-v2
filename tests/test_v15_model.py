"""V1.5.11: the prediction model. Features that use no later bar, labels from the simulator's own rules,
walk-forward rows that never overlap what is predicted, and the model's signals as a screen block.

Synthetic data only. Nothing here reads the data snapshot. Training in these tests runs on the processor.
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from test_v15_book import _clock, _dt, _hourly, _m1_of, _tape

from atlas.atlas_core.labels import LabelSpec, template_outcomes
from atlas.atlas_core.rewards import execution_template
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.timealign import ns
from atlas.execution import prepare_tape
from atlas.local_research import autoscreen
from atlas.local_research.autoscreen import parse_idea
from atlas.local_research.dsl import ALL_FAMILIES, MODEL_FAMILIES, SEARCH_FAMILIES, signal_directions
from atlas.local_research.evaluate import DiscoveryContext, make_candidate
from atlas.ml_research import predictor
from atlas.ml_research.predictor import LABELS, THRESHOLDS, attach_predictions, build_features, fit_predict, fold_rows, information, labels_at, model_candidates, walk_forward


def _market(seed: int, days: int):
    """An M5 tape with the weekends left in, and the hourly, four-hourly and daily bars made from it."""
    tape = _tape(seed, days * 288, _dt(2019, 1, 7))
    hourly = _hourly(tape)

    def slower(rule):
        groups = tape.groupby(tape["open_time"].dt.floor(rule))
        return pd.DataFrame({
            "open_time": groups["open_time"].first(), "close_time": groups["close_time"].last(),
            "bid_o": groups["bid_o"].first(), "bid_h": groups["bid_h"].max(), "bid_l": groups["bid_l"].min(), "bid_c": groups["bid_c"].last(),
            "ask_o": groups["ask_o"].first(), "ask_h": groups["ask_h"].max(), "ask_l": groups["ask_l"].min(), "ask_c": groups["ask_c"].last(),
        }).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    hourly = hourly.copy()
    hourly["gu_mid"] = 1.30 + np.cumsum(rng.normal(0, 0.0004, len(hourly)))
    hourly["eg_mid"] = 0.87 + np.cumsum(rng.normal(0, 0.0002, len(hourly)))
    hourly["triangle_residual"] = rng.normal(0, 1e-5, len(hourly))
    return tape, hourly, slower("4h"), slower("D")


def test_features_use_no_later_bar_and_no_slower_bar_that_has_not_closed():
    tape, hourly, h4, daily = _market(31, 40)
    full = build_features(hourly, h4, daily)
    names = [name for name in full.columns if name != "close_time"]
    assert len(names) > 35 and {"ret_1", "pos_96", "hour_sin", "partner_ret_4", "lead_16", "cross_ret_1", "triangle", "above_swing_high", "h4_ret_1", "d_ret_5"} <= set(names)
    assert str(full[names].dtypes.iloc[0]) == "float32" and np.isfinite(full[names].to_numpy()[400:]).mean() > 0.97
    # The row decided at bar k is the same whether or not bars after k exist.
    for cut in (300, 555, 900):
        part = build_features(hourly.iloc[:cut].reset_index(drop=True), h4, daily)
        assert np.allclose(part[names].to_numpy(), full[names].to_numpy()[:cut], equal_nan=True), cut
    # A daily bar counts only once it has closed: changing the day in progress changes nothing decided during it.
    altered = daily.copy()
    last_day = altered.index[-1]
    altered.loc[last_day, ["bid_c", "ask_c"]] += 0.0100
    again = build_features(hourly, h4, altered)
    during = np.asarray(full["close_time"] < daily.loc[last_day, "close_time"])
    assert np.allclose(again[names].to_numpy()[during], full[names].to_numpy()[during], equal_nan=True)
    assert during.sum() < len(full)                                      # the bar that closes with the day does see it
    assert not np.allclose(again[["d_ret_1"]].to_numpy()[~during], full[["d_ret_1"]].to_numpy()[~during], equal_nan=True)


def test_labels_are_the_simulators_own_outcomes_at_the_decision():
    tape, hourly, _, _ = _market(32, 12)
    label = LABELS[0]
    decisions = pd.to_datetime(hourly["close_time"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    got = labels_at(tape, decisions, label)
    template = execution_template(label["stop_pips"], label["reward_risk"])
    whole = template_outcomes(prepare_tape(tape), LabelSpec(Decimal(template["stop"]), Decimal(template["target"]), label["hold"]))
    at = np.searchsorted(whole["decision_ns"], decisions)
    assert np.array_equal(whole["decision_ns"][at], decisions)
    assert np.allclose(got["long_r"], whole["long_r"][at], equal_nan=True) and np.allclose(got["short_r"], whole["short_r"][at], equal_nan=True)
    assert np.allclose(got["target"], got["long_r"] - got["short_r"], equal_nan=True) and np.isfinite(got["target"]).sum() > 200
    # Both sides pay the spread, so buying plus selling at the same moment loses on average.
    assert np.nanmean(got["long_r"] + got["short_r"]) < 0
    # A decision time that is not a bar close on the tape has no label.
    off = labels_at(tape, decisions + 60 * 10**9, label)
    assert np.isnan(off["target"]).all() and (off["label_end_ns"] == -1).all()


def test_walk_forward_rows_never_reach_into_what_is_predicted():
    hour = 3600 * 10**9
    decisions = ns(_dt(2005, 1, 3)) + np.arange(0, 24 * 365 * 8, 6, dtype=np.int64) * hour      # every six hours, 2005 to 2012
    ends = decisions + 4 * hour
    target = np.sin(np.arange(len(decisions))).astype(float)
    target[::50] = np.nan                                                # some rows have no label
    train_end, test_start, test_end = _dt(2010, 12, 31, 23, 59, 59), _dt(2011, 1, 1), _dt(2011, 12, 31, 23, 59, 59)
    fit, stop, predict = fold_rows(decisions, ends, target, train_end, test_start, test_end)
    assert fit.sum() > 5000 and stop.sum() > 1000 and predict.sum() > 1000
    assert not (fit & stop).any() and not (fit & predict).any() and not (stop & predict).any()
    assert ends[fit].max() < decisions[stop].min()                       # fitted rows are resolved before the stopping months begin
    assert ends[stop].max() <= ns(train_end) < decisions[predict].min()   # and everything trained on is resolved before the first prediction
    assert decisions[predict].max() <= ns(test_end) and np.isfinite(target[fit | stop]).all()
    assert (decisions[stop].min() - ns(train_end)) / (24 * hour) > -366   # the stopping months are the last twelve
    # A row decided before the window ends but resolved after it is purged.
    late = ends.copy()
    edge = int(np.flatnonzero(decisions <= ns(train_end))[-1])
    late[edge] = ns(test_start) + hour
    assert fold_rows(decisions, ends, target, train_end, test_start, test_end)[1][edge] == np.isfinite(target[edge])
    assert not fold_rows(decisions, late, target, train_end, test_start, test_end)[1][edge]


def test_the_model_finds_a_planted_pattern_and_only_predicts_its_own_window():
    rng = np.random.default_rng(7)
    rows = 24 * 365 * 4
    stamps = pd.date_range("2005-01-03", periods=rows, freq="h", tz="UTC")
    table = pd.DataFrame({"close_time": stamps, "a": rng.normal(size=rows).astype(np.float32), "b": rng.normal(size=rows).astype(np.float32), "noise": rng.normal(size=rows).astype(np.float32)})
    decisions = stamps.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    target = (0.3 * table["a"].to_numpy() - 0.2 * (table["b"].to_numpy() > 0) + rng.normal(0, 1.0, rows)).astype(float)
    labels = {"target": target, "label_end_ns": decisions + 4 * 3600 * 10**9}
    folds = (Fold("s2007", _dt(2006, 12, 31, 23, 59, 59), _dt(2007, 1, 1), _dt(2007, 12, 31, 23, 59, 59)), Fold("s2008", _dt(2007, 12, 31, 23, 59, 59), _dt(2008, 1, 1), _dt(2008, 12, 31, 23, 59, 59)))
    predictions, scaled, steps = walk_forward(table, labels, folds=folds, device="cpu")
    inside = (decisions >= ns(_dt(2007, 1, 1))) & (decisions <= ns(_dt(2008, 12, 31, 23, 59, 59)))
    assert np.isfinite(predictions[inside]).all() and np.isnan(predictions[~inside]).all()      # nothing is predicted for a month it trained on
    # The same predictions in units of their own typical size, measured before the months predicted.
    assert np.isnan(scaled[~inside]).all() and all(step["typical_size"] > 0 for step in steps)
    first = (decisions >= ns(_dt(2007, 1, 1))) & (decisions <= ns(_dt(2007, 12, 31, 23, 59, 59)))
    assert np.allclose(scaled[first], predictions[first] / steps[0]["typical_size"]) and 0.5 < np.std(scaled[first]) < 2.0
    assert [step["period"] for step in steps] == ["s2007", "s2008"] and all(step["information"] > 0.15 for step in steps)
    assert all(step["top_features"][0] == "a" and "noise" not in step["top_features"][:2] for step in steps)
    assert steps[1]["fit_rows"] > steps[0]["fit_rows"] and all(step["trees"] >= 1 and step["device"] == "cpu" for step in steps)
    assert set(steps[0]["share_above_each_threshold"]) == {str(level) for level in THRESHOLDS}
    assert information(np.arange(200.0), np.arange(200.0)) == pytest.approx(1.0) and information(np.zeros(200), np.arange(200.0)) is None
    with pytest.raises(ValueError):
        fit_predict(table[["a", "b", "noise"]].to_numpy(), target, np.zeros(rows, dtype=bool), np.zeros(rows, dtype=bool), inside, device="cpu")


def test_the_models_signals_are_a_block_only_the_screen_of_a_trained_model_uses():
    assert set(MODEL_FAMILIES) == {"model", "model_z"} and "model" in ALL_FAMILIES
    assert "model" not in autoscreen.BLOCKS and not any("'model'" in focus for focus in autoscreen.FOCI)
    assert not any(part == "model" for name in SEARCH_FAMILIES for part in name.split("+"))
    assert "model" not in autoscreen.building_blocks()["directional_families"]
    reply = '{"name": "use_the_model", "reason": "Trade the predictions of the trained model.", "variants": [{"family": "model", "timeframe": "H1", "params": {"model": 0, "threshold": 5}, "calendar": {}, "direction": "both", "stop_pips": 30, "reward_risk": "1.0", "hold": 240}]}'
    assert parse_idea(reply) is None                                     # the language model cannot propose it
    assert all(autoscreen.sampled_idea(seq) is None or all("model" not in c["family"].split("+") for c in autoscreen.sampled_idea(seq)["candidates"]) for seq in range(40))

    frame = pd.DataFrame({"close_time": pd.date_range("2021-03-01 01:00", periods=6, freq="h", tz="UTC"), "bid_c": [1.2] * 6, "pred_0": [0.01, 0.06, -0.06, np.nan, 0.05, -0.20], "pred_1": [0.0] * 6})
    assert signal_directions("model", {"model": 0, "threshold": 5}, frame).tolist() == [0, 1, -1, 0, 1, -1]
    assert signal_directions("model", {"model": 0, "threshold": 10}, frame).tolist() == [0, 0, 0, 0, 0, -1]
    assert not signal_directions("model", {"model": 1, "threshold": 1}, frame).any()
    assert not signal_directions("model", {"model": 2, "threshold": 1}, frame).any()            # no predictions for that model: no signal
    frame["z_2"] = [0.4, 1.6, -1.6, np.nan, 2.4, -3.1]
    assert signal_directions("model_z", {"model": 2, "sigmas": 15}, frame).tolist() == [0, 1, -1, 0, 1, -1]
    assert signal_directions("model_z", {"model": 2, "sigmas": 30}, frame).tolist() == [0, 0, 0, 0, 0, -1]
    assert not signal_directions("model_z", {"model": 0, "sigmas": 10}, frame).any()
    # The variants the screen judges carry the exit their model was trained for.
    # V2.0.2: only the euro is simulated, so a model's variants cannot be built for a support pair.
    with pytest.raises(ValueError):
        model_candidates("GBP_USD", "M15")
    variants = model_candidates("EUR_USD", "M15")
    assert len(variants) == len(LABELS) * len(THRESHOLDS) == 20 and len({v["candidate_hash"] for v in variants}) == len(variants)
    assert [v["family"] for v in variants] == ["model"] * 10 + ["model_z"] * 10 and {v["params"].get("sigmas") for v in variants[10:]} == {10, 15, 20, 25, 30}
    assert (variants[10]["stop_pips"], variants[10]["hold"], variants[15]["stop_pips"], variants[15]["hold"]) == (90, 1440, 120, 2880)
    for variant in variants:
        label = LABELS[variant["params"]["model"]]
        assert (variant["stop_pips"], variant["reward_risk"], variant["hold"], variant["instrument"]) == (label["stop_pips"], label["reward_risk"], label["hold"], "EUR_USD")


def test_predictions_are_matched_to_bars_by_their_close_and_then_traded(tmp_path):
    chunks = [_tape(60 + index, 85 * 288, _dt(year, 1, 10), drift=1) for index, year in enumerate((2019, 2020, 2021))]
    tape = pd.concat(chunks, ignore_index=True)
    hourly = _hourly(tape)
    periods = tuple(Fold(f"s{year}", _dt(year, 1, 31, 23, 59, 59), _dt(year, 2, 1), _dt(year, 3, 28, 23, 59, 59)) for year in (2019, 2020, 2021))
    context = DiscoveryContext({"M5": tape, "H1": hourly}, tape, m1=_m1_of(tape), folds=periods)
    candidate = make_candidate("model", "H1", {"model": 0, "threshold": 5}, None, stop_pips=30, reward_risk="1.0", hold=240)
    assert context.evaluate(candidate)["closed_trades"] == 0             # no predictions attached yet: nothing to trade

    stamps = pd.to_datetime(hourly["close_time"], utc=True)
    # "Buy" at 08:00 every day, nothing otherwise; handed over out of order and with rows missing.
    table = pd.DataFrame({"close_time": stamps, "pred_0": np.where(stamps.dt.hour == 8, 0.30, 0.0)})
    table = table[stamps.dt.day != 15].sample(frac=1.0, random_state=3).reset_index(drop=True)
    assert attach_predictions(context, "H1", table) == ["pred_0"]
    column = context.signals["H1"].frame["pred_0"].to_numpy()
    frame_stamps = pd.to_datetime(context.signals["H1"].frame["close_time"], utc=True)
    assert np.isnan(column[np.asarray(frame_stamps.dt.day == 15)]).all()                         # a bar with no prediction stays empty
    assert np.allclose(column[np.asarray((frame_stamps.dt.hour == 8) & (frame_stamps.dt.day != 15))], 0.30)
    result = context.evaluate(candidate)
    same_as_clock = context.evaluate(_clock(8, 1, stop_pips=30, reward_risk="1.0"))
    assert 100 < result["closed_trades"] < same_as_clock["closed_trades"] and result["score"] > 0   # the 15th of each month is skipped
