"""V1.4: ten closed trades in every test year, and two-family combinations.

Synthetic tapes only. Nothing here reads the data snapshot.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from atlas.atlas_core.interfaces import OrderIntent
from atlas.atlas_core.metrics import (
    INSUFFICIENT_EVIDENCE,
    MIN_TRADES_PER_YEAR,
    OBJECTIVE_ID,
    QUALIFIED,
    UNQUALIFIED,
    FoldMetrics,
    assess_folds,
    below_evidence_floor,
    fold_metrics_from_result,
)
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.stops import price_ticks
from atlas.atlas_core.timealign import ns
from atlas.execution import SimConfig, simulate
from atlas.local_research.dsl import (
    COMBINED_FAMILIES,
    FAMILIES,
    SEARCH_FAMILIES,
    SINGLE_FAMILIES,
    SpecError,
    candidate_id,
    canonical_family,
    family_bounds,
    family_parts,
    signal_directions,
    split_params,
)
from atlas.local_research.evaluate import DiscoveryContext, make_candidate

UTC = timezone.utc
M5 = timedelta(minutes=5)


def _dt(*parts) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def _tape(seed: int, bars: int, start: datetime) -> pd.DataFrame:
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
            "open_time": start + index * M5, "close_time": start + (index + 1) * M5,
            "bid_o": float(opened), "bid_h": float(max(moves)), "bid_l": float(min(moves)), "bid_c": float(price),
            "ask_o": float(opened + spread), "ask_h": float(max(moves) + spread), "ask_l": float(min(moves) + spread), "ask_c": float(price + spread),
            "complete": True,
        })
    frame = pd.DataFrame(rows)
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame["close_time"] = pd.to_datetime(frame["close_time"], utc=True)
    return frame


def _m1_of(tape: pd.DataFrame):
    times, lows, highs = [], [], []
    for row in tape.itertuples(index=False):
        for minute in range(5):
            times.append(ns((row.open_time + timedelta(minutes=minute)).to_pydatetime()))
            lows.append(row.bid_l if minute == 2 else row.bid_o)
            highs.append(row.ask_h if minute == 3 else row.ask_o)
    return np.asarray(times, dtype=np.int64), price_ticks(lows), price_ticks(highs)


def _fold(fold_id, returns, per_year, *, drawdown=0.03):
    return FoldMetrics(fold_id, True, None, drawdown, sum(per_year.values()), {year for year, count in per_year.items() if count}, eligible_returns=list(returns), trades_by_year=dict(per_year))


# ----- ten closed trades in every test year ----------------------------------


def test_every_test_year_needs_ten_closed_trades():
    assert MIN_TRADES_PER_YEAR == 10
    steady = [
        _fold("f2017_2018", [0.02, 0.01], {2017: 11, 2018: 10}),
        _fold("f2019_2020", [0.01, 0.01], {2019: 10, 2020: 14}),
        _fold("f2021_2023", [0.01, 0.02, 0.01], {2021: 10, 2022: 10, 2023: 10}),
    ]
    verdict = assess_folds(steady, m1_unresolved=0)
    assert verdict.status == QUALIFIED and verdict.score is not None

    # 21 trades in the fold, which the old floor accepted, but only nine of them in 2018.
    lopsided = [_fold("f2017_2018", [0.02, 0.01], {2017: 12, 2018: 9}), steady[1], steady[2]]
    verdict = assess_folds(lopsided, m1_unresolved=0)
    assert verdict.status == INSUFFICIENT_EVIDENCE
    assert verdict.score is None and verdict.selection_score is None and not verdict.qualified
    assert verdict.reasons == ["trades_per_year:2018"]
    assert below_evidence_floor(lopsided[0]) == "trades_per_year:2018"
    assert below_evidence_floor(steady[0]) is None

    # 30 trades over three years, none of them in the last one.
    stale = [steady[0], steady[1], _fold("f2021_2023", [0.02, 0.02, 0.0], {2021: 15, 2022: 15, 2023: 0})]
    verdict = assess_folds(stale, m1_unresolved=0)
    assert verdict.status == INSUFFICIENT_EVIDENCE and verdict.score is None
    assert "trades_per_year:2023" in verdict.reasons and not any(reason.startswith("trade_count") for reason in verdict.reasons)

    # V1.5 withdrew the separate 21 per fold rule. Ten in each year is the floor.
    twenty = [_fold("f2017_2018", [0.02, 0.01], {2017: 10, 2018: 10}), steady[1], steady[2]]
    assert assess_folds(twenty, m1_unresolved=0).status == QUALIFIED
    assert below_evidence_floor(twenty[0]) is None

    # A losing book that trades often enough still has a score. The floor is about evidence, not about profit.
    losing = [_fold("f2017_2018", [-0.02, -0.01], {2017: 40, 2018: 40}), steady[1], steady[2]]
    verdict = assess_folds(losing, m1_unresolved=0)
    assert verdict.status == UNQUALIFIED and verdict.score is not None

    with pytest.raises(ValueError):
        assess_folds([FoldMetrics("a", True, None, 0.02, 30, {2017}, eligible_returns=[0.01])], m1_unresolved=0)


def test_trades_are_counted_in_the_year_they_were_decided():
    # Decided at the last bar of 2018. The market reopens on 2 January 2019, so that is where the order fills.
    old = _tape(1, 3, _dt(2018, 12, 31, 21, 45))
    new = _tape(2, 40, _dt(2019, 1, 2, 0, 0))
    tape = pd.concat([old, new], ignore_index=True)
    decision = old["close_time"].iloc[-1].to_pydatetime()
    intent = OrderIntent(decision, "EUR_USD", 1, Decimal("0.0100"), Decimal("0.0100"), timedelta(minutes=30), "s", "m", "M5")
    result = simulate(tape, [intent], SimConfig(max_drawdown=Decimal("1")))
    trade = result.trades[0]
    assert trade.decision_time.year == 2018 and trade.entry_time.year == 2019
    metrics = fold_metrics_from_result("f", result, [(2017, 12), (2018, 12)])
    # Every year of the window is listed, the empty one with zero.
    assert metrics.trades_by_year == {2017: 0, 2018: 1}
    assert metrics.years == {2018}
    assert metrics.raw["trades_by_year"] == {"2017": 0, "2018": 1}


def test_a_fold_with_one_thin_year_stops_with_no_score():
    # One test window that covers the last day of 2018 and the first days of 2019.
    tape = _tape(9, 42 * 288, _dt(2018, 12, 10))
    fold = Fold("fx", _dt(2018, 12, 30, 23, 59, 59), _dt(2018, 12, 31), _dt(2019, 1, 11, 23, 59, 59))
    context = DiscoveryContext({"M5": tape}, tape, m1=_m1_of(tape), folds=(fold,))
    # A wide stop and a four hour hold: about six trades a day, so one day of 2018 cannot reach ten.
    candidate = make_candidate("candle_stats", "M5", {"lookback": 1}, None, stop_pips=30, reward_risk="2.0", hold=240)
    payload = context.evaluate(candidate)
    counts = payload["folds"][0]["trades_by_year"]
    assert payload["folds"][0]["closed_trades"] >= 21  # the old floor alone would have scored it
    assert 0 < counts["2018"] < 10 <= counts["2019"]
    assert payload["status"] == INSUFFICIENT_EVIDENCE and payload["score"] is None
    assert "trades_per_year:2018" in payload["reasons"] and "trade_count:fx" not in payload["reasons"]
    assert payload["stopped_at"] == "fx"


# ----- two-family combinations -----------------------------------------------


def test_combined_family_names():
    assert len(SINGLE_FAMILIES) == 11 and len(COMBINED_FAMILIES) == 55 and len(SEARCH_FAMILIES) == 66
    assert len(set(SEARCH_FAMILIES)) == 66
    assert all(canonical_family(name) == name for name in SEARCH_FAMILIES)
    assert canonical_family("rsi+breakout") == canonical_family("breakout+rsi") == "breakout+rsi"
    assert family_parts("rsi") == ("rsi",) and family_parts("rsi+breakout") == ("breakout", "rsi")
    for bad in ("rsi+rsi", "rsi+breakout+momentum", "rsi+macd", "", "rsi+"):
        with pytest.raises(SpecError):
            family_parts(bad)
    bounds = family_bounds("breakout+rsi")
    assert bounds == {"breakout.lookback": (5, 96), "rsi.period": (2, 20), "rsi.low": (20, 40), "rsi.high": (60, 80)}
    assert family_bounds("rsi") is FAMILIES["rsi"]
    params = {"breakout.lookback": 24, "rsi.period": 7, "rsi.low": 30, "rsi.high": 70}
    assert split_params("rsi+breakout", params) == [("breakout", {"lookback": 24}), ("rsi", {"period": 7, "low": 30, "high": 70})]
    # Either spelling is the same strategy.
    assert candidate_id("rsi+breakout", "M5", params, {"month": 1}) == candidate_id("breakout+rsi", "M5", params, {"month": 1})
    assert candidate_id("breakout+rsi", "M5", params, {"month": 1}) != candidate_id("breakout", "M5", {"lookback": 24}, {"month": 1})


def test_a_combined_family_trades_only_where_both_parts_agree():
    tape = _tape(3, 3000, _dt(2019, 3, 4))
    trend = signal_directions("ma_trend", {"fast": 6, "slow": 30}, tape)
    burst = signal_directions("momentum", {"lookback": 3, "threshold_pips": 2}, tape)
    both = signal_directions("ma_trend+momentum", {"ma_trend.fast": 6, "ma_trend.slow": 30, "momentum.lookback": 3, "momentum.threshold_pips": 2}, tape)
    assert np.array_equal(both, np.where(trend == burst, trend, 0))
    assert 0 < np.count_nonzero(both) < min(np.count_nonzero(trend), np.count_nonzero(burst))
    # Where the combination trades, both parts point that way. Where they disagree, it stays out.
    assert np.array_equal(both[both != 0], trend[both != 0]) and np.array_equal(both[both != 0], burst[both != 0])
    assert not both[(trend == 1) & (burst == -1)].any() and not both[(trend == -1) & (burst == 1)].any()
    # Written the other way round it is the same signal.
    swapped = signal_directions("momentum+ma_trend", {"ma_trend.fast": 6, "ma_trend.slow": 30, "momentum.lookback": 3, "momentum.threshold_pips": 2}, tape)
    assert np.array_equal(swapped, both)
    with pytest.raises(SpecError):
        signal_directions("ma_trend+macd", {}, tape)


def test_combined_candidates_are_validated_sampled_and_stepped_like_any_other():
    from atlas.local_research.search import clamp_params, coverage_design, neighbors, sample_params

    params = {"breakout.lookback": 24, "rsi.period": 7, "rsi.low": 30, "rsi.high": 70}
    shape = dict(stop_pips=15, reward_risk="2.0", hold=240)
    candidate = make_candidate("rsi+breakout", "M5", params, {"weekday": 2}, **shape)
    assert candidate["family"] == "breakout+rsi" and candidate["params"] == params
    assert candidate["candidate_hash"] == make_candidate("breakout+rsi", "M5", params, {"weekday": 2}, **shape)["candidate_hash"]
    assert candidate["candidate_hash"] != make_candidate("rsi", "M5", {"period": 7, "low": 30, "high": 70}, {"weekday": 2}, **shape)["candidate_hash"]
    with pytest.raises(SpecError):
        make_candidate("breakout+rsi", "M5", {"lookback": 24, "period": 7, "low": 30, "high": 70}, {"weekday": 2}, **shape)  # names must say which part
    with pytest.raises(SpecError):
        make_candidate("breakout+rsi", "M5", {**params, "breakout.lookback": 500}, {"weekday": 2}, **shape)

    rng = random.Random(4)
    for family in ("ma_trend+rsi", "breakout+vol_bands", "smt+triangle"):
        bounds = family_bounds(family)
        for _ in range(50):
            drawn = sample_params(rng, family)
            assert set(drawn) == set(bounds)
            assert all(bounds[name][0] <= value <= bounds[name][1] for name, value in drawn.items())
            if family == "ma_trend+rsi":
                assert drawn["ma_trend.fast"] < drawn["ma_trend.slow"] and drawn["rsi.low"] < drawn["rsi.high"]
    repaired = clamp_params("ma_trend+rsi", {"ma_trend.fast": 48, "ma_trend.slow": 10, "rsi.period": 99, "rsi.low": 40, "rsi.high": 60})
    assert repaired == {"ma_trend.fast": 5, "ma_trend.slow": 10, "rsi.period": 20, "rsi.low": 40, "rsi.high": 60}

    # Every neighbour moves one knob. The knobs of both parts are all reachable.
    moved = set()
    for child in neighbors(candidate):
        knobs = [name for name in ("stop_pips", "reward_risk", "hold", "direction") if child[name] != candidate[name]]
        knobs += [name for name in params if child["params"][name] != params[name]]
        assert len(knobs) == 1
        assert (child["slice"], child["timeframe"], child["family"]) == ("weekday:2", "M5", "breakout+rsi")
        moved.add(knobs[0])
    assert moved == {"stop_pips", "reward_risk", "hold", "direction", "breakout.lookback", "rsi.period", "rsi.low", "rsi.high"}

    first = coverage_design({"month": 3}, "H1", "breakout+momentum", seed=17)
    assert [item["candidate_hash"] for item in first] == [item["candidate_hash"] for item in coverage_design({"month": 3}, "H1", "breakout+momentum", seed=17)]
    assert len(first) == 6 and {item["family"] for item in first} == {"breakout+momentum"}


def test_a_combined_candidate_is_scored_by_the_same_path():
    tape = _tape(21, 33 * 288, _dt(2019, 2, 25))
    folds = (
        Fold("fa", _dt(2019, 3, 3, 23, 59, 59), _dt(2019, 3, 4), _dt(2019, 3, 8, 23, 59, 59)),
        Fold("fb", _dt(2019, 3, 10, 23, 59, 59), _dt(2019, 3, 11), _dt(2019, 3, 15, 23, 59, 59)),
        Fold("fc", _dt(2019, 3, 17, 23, 59, 59), _dt(2019, 3, 18), _dt(2019, 3, 22, 23, 59, 59)),
    )
    context = DiscoveryContext({"M5": tape}, tape, m1=_m1_of(tape), folds=folds)
    shape = dict(stop_pips=5, reward_risk="1.5", hold=30)
    params = {"candle_stats.lookback": 1, "ma_trend.fast": 3, "ma_trend.slow": 12}
    combined = context.evaluate(make_candidate("ma_trend+candle_stats", "M5", params, None, **shape), keep_trades=True)
    assert combined["family"] == "candle_stats+ma_trend" and combined["params"] == params
    assert combined["objective"] == OBJECTIVE_ID and combined["status"] in (QUALIFIED, UNQUALIFIED)
    assert combined["score"] is not None and combined["m1"]["unresolved"] == 0
    assert all(fold["trades_by_year"]["2019"] >= 10 for fold in combined["folds"])

    # Every order of the combination was decided on a bar where both parts agreed.
    frame = context.signals["M5"].frame
    trend = signal_directions("ma_trend", {"fast": 3, "slow": 12}, frame)
    candle = signal_directions("candle_stats", {"lookback": 1}, frame)
    decided_at = {int(value): index for index, value in enumerate(context.signals["M5"].stamp_ns.tolist())}
    for trade in combined["trades"]:
        bar = decided_at[ns(datetime.fromisoformat(trade["entry"]))]  # filled at the open that equals the decision bar's close
        assert trend[bar] == candle[bar] == trade["direction"]
    single = context.evaluate(make_candidate("candle_stats", "M5", {"lookback": 1}, None, **shape))
    assert single["candidate_hash"] != combined["candidate_hash"]


def test_search_proposes_combinations_and_the_page_shows_the_checks(tmp_path):
    from atlas.local_research.dashboard import load_state, render, shortlist_path
    from atlas.local_research.ledger import Ledger
    from atlas.local_research.service import SearchPlan, search_config_hash

    path = tmp_path / "discovery_v14.sqlite"
    ledger = Ledger(path, evaluator_version="1.4.0", config_hash=search_config_hash(), data_hash="d", seed=17, objective=OBJECTIVE_ID, cost_model="cost-a")
    plan = SearchPlan(ledger, timeframes=("M5",), seed=17)
    families = set()
    taken: set = set()
    for _ in range(12):
        batch = plan._coverage(("M5",), taken)
        if not batch:
            break
        families |= {item.candidate["family"] for item in batch}
    assert any("+" in name for name in families) and any("+" not in name for name in families)

    row = {
        "candidate_hash": "abc", "objective": OBJECTIVE_ID, "cost_model": "cost-a", "score": 0.0187, "status": QUALIFIED, "qualified": True, "reasons": [],
        "slice": "month:2", "calendar": {"month": 2}, "timeframe": "M5", "family": "breakout+rsi", "params": {"breakout.lookback": 24},
        "stop_pips": 15, "reward_risk": "3.0", "hold": 960, "direction": "short", "max_drawdown": 0.0218, "eligible_months": 7,
        "folds": [{"closed_trades": 40}, {"closed_trades": 40}, {"closed_trades": 60}], "m1": {"unresolved": 0}, "origin": "refine",
    }
    ledger.start("abc", row["family"], row["params"], None, "specialist", 17, slice_key="month:2", timeframe="M5", origin="refine")
    ledger.record_scored(row)
    ledger.complete("abc", row, 0.1)
    ledger.conn.execute("UPDATE trials SET heartbeat_utc=? WHERE candidate_hash=?", ("2020-01-01T00:00:00+00:00", "abc"))
    ledger.conn.commit()
    ledger.start("live", "rsi", {"lookback": 8}, None, "specialist", 17, slice_key="weekday:1", timeframe="M5", origin="coverage")
    ledger.close()

    page = render(load_state(path))
    assert page.count("class='training'") == 1
    assert "Training now: Tuesday" in page
    assert "Tuesday <span class='now'>training</span>" in page
    assert "February <span class='now'>training</span>" not in page
    assert "A qualified row is a shortlist entry, not a finding" in page
    assert "10 closed trades in every test year" in page
    assert "The checks have not been run for this ledger" in page
    assert "breakout+rsi" in page and "<td>7</td>" in page  # the months the score rests on are shown beside it

    target = shortlist_path(path)
    assert target.name == "shortlist_discovery_v14.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps({"rows": [{
        "slice": "month:2", "score": 0.0187, "timeframe": "M5", "family": "breakout+rsi", "positive_months": "6/7", "scored_in_slice": 1224,
        "sharpe_per_month": 0.9026, "noise_best_sharpe": 1.4253, "above_noise_best": False, "score_at_1_5x_costs": 0.0094, "stress_pass_1_5x": True,
        "history_score_2011_2016": -0.0082, "history_folds_positive": 1,
    }]}), encoding="utf-8")
    page = render(load_state(path))
    assert "The checks have not been run" not in page
    assert "0.90 against 1.43: not above" in page
    assert "+0.00940: passes" in page
    assert "-0.00820 (1 of 3 windows up)" in page
