"""V1.3: the single discovery score, the seed rule and the M1 stop comparison.

Expected values are worked by hand in the comments. Nothing here reads the data snapshot.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from atlas.atlas_core.interfaces import OrderIntent
from atlas.atlas_core.metrics import (
    INSUFFICIENT_EVIDENCE,
    OBJECTIVE_ID,
    QUALIFIED,
    SCORE_TARGET,
    UNQUALIFIED,
    FoldMetrics,
    assess_folds,
    discovery_score,
    eligible_month_returns,
    eligible_months,
    fold_metrics_from_result,
    geometric_monthly,
    monthly_returns,
)
from atlas.atlas_core.policy import DISCOVERY_CONFIG, cost_model_id
from atlas.atlas_core.simulator import _drawdown
from atlas.atlas_core.stops import StopCheck, price_ticks, verify_stops
from atlas.atlas_core.timealign import ns
from atlas.execution import SimConfig, Trade, prepare_tape, simulate
from atlas.local_research.ledger import (
    SCOPE_SLICE,
    SCOPE_SLICE_QUALIFIED,
    IncompatibleResume,
    Ledger,
    LedgerLocationError,
    lineage_scope,
)

UTC = timezone.utc
MONEY = 10**8
NO_COST = dict(slippage_pips=Decimal("0"), adverse_cost_pips=Decimal("0"), fee_per_unit_side=Decimal("0"), financing_long_annual=Decimal("0"), financing_short_annual=Decimal("0"))


def _dt(*parts) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def _curve(points):
    """Equity curve arrays from (time, USD) points."""
    times = np.asarray([ns(stamp) for stamp, _ in points], dtype=np.int64)
    equity = np.asarray([int(Decimal(str(value)) * MONEY) for _, value in points], dtype=np.int64)
    return times, equity


def _bar(open_time, bid, *, spread="0.0002", high=None, low=None, minutes=5):
    """One candle. `high` and `low` are bid prices; the ask is the bid plus the spread."""
    bid_o = Decimal(bid)
    gap = Decimal(spread)
    bid_h = Decimal(high) if high is not None else bid_o
    bid_l = Decimal(low) if low is not None else bid_o
    return {
        "open_time": open_time,
        "close_time": open_time + timedelta(minutes=minutes),
        "bid_o": bid_o, "bid_h": bid_h, "bid_l": bid_l, "bid_c": bid_o,
        "ask_o": bid_o + gap, "ask_h": bid_h + gap, "ask_l": bid_l + gap, "ask_c": bid_o + gap,
        "complete": True,
    }


def _intent(when, direction, stop="0.0010", target="0.0030", hold_minutes=600, strategy="s"):
    return OrderIntent(when, "EUR_USD", direction, Decimal(stop), None if target is None else Decimal(target), timedelta(minutes=hold_minutes), strategy, "m", "M5")


def _fold(fold_id, returns, *, trades=30, drawdown=0.03, years=(2017, 2018), per_year=None):
    if per_year is None:
        per_year = {year: trades // len(years) for year in years}
    return FoldMetrics(fold_id, True, None, drawdown, trades, set(years), eligible_returns=list(returns), trades_by_year=per_year)


# ----- score definition ------------------------------------------------------


def test_eligible_months_follow_the_calendar_rule():
    start, end = _dt(2017, 1, 1), _dt(2018, 12, 31, 23, 59, 59)
    assert eligible_months({"month": 1}, start, end) == [(2017, 1), (2018, 1)]
    assert eligible_months({"month": 12}, _dt(2021, 1, 1), _dt(2023, 12, 31, 23, 59, 59)) == [(2021, 12), (2022, 12), (2023, 12)]
    # A weekday, an hour, a session and no restriction can trade in every month.
    for calendar in ({"weekday": 2}, {"hour": 13}, {"session": "london"}, {}, None):
        months = eligible_months(calendar, start, end)
        assert len(months) == 24 and months[0] == (2017, 1) and months[-1] == (2018, 12)


def test_month_book_is_scored_on_its_month_and_keeps_the_carried_exit():
    # A January book. +1% in January 2017, a position opened on 31 January that
    # closes +0.5% on 2 February, nothing until +1% in January 2018.
    curve = _curve([
        (_dt(2016, 12, 12), "10000"),
        (_dt(2017, 1, 10, 12), "10100"),
        (_dt(2017, 1, 31, 21), "10100"),
        (_dt(2017, 2, 2, 9), "10150.5"),
        (_dt(2017, 6, 15), "10150.5"),
        (_dt(2018, 1, 20), "10252.005"),
        (_dt(2019, 1, 2), "10252.005"),
    ])
    months = eligible_months({"month": 1}, _dt(2017, 1, 1), _dt(2018, 12, 31, 23, 59, 59))
    rows = eligible_month_returns(*curve, months)
    assert [(row["year"], row["month"]) for row in rows] == [(2017, 1), (2018, 1)]
    # 10000 -> 10150.5 and 10150.5 -> 10252.005
    assert rows[0]["return"] == Decimal("0.01505")
    assert rows[1]["return"] == Decimal("0.01")
    score = discovery_score(row["return"] for row in rows)
    assert score == pytest.approx(math.sqrt(1.01505 * 1.01) - 1, abs=1e-12)
    # The retired full-calendar number spreads the same money over 25 months.
    stamps = [datetime.fromtimestamp(value / 1e9, tz=UTC) for value in curve[0].tolist()]
    legacy = float(geometric_monthly(row["return"] for row in monthly_returns(stamps[1:], [Decimal(int(v)) / MONEY for v in curve[1].tolist()][1:], Decimal("10000"))))
    assert legacy == pytest.approx(1.0252005 ** (1 / 25) - 1, abs=1e-9)
    assert score > 10 * legacy


def test_weekday_book_counts_every_month_and_an_idle_month_is_flat_not_missing():
    curve = _curve([
        (_dt(2016, 12, 12), "10000"),
        (_dt(2017, 1, 18), "10200"),
        (_dt(2017, 3, 8), "10302"),
        (_dt(2017, 4, 3), "10302"),
    ])
    months = eligible_months({"weekday": 2}, _dt(2017, 1, 1), _dt(2017, 3, 31, 23, 59, 59))
    rows = eligible_month_returns(*curve, months)
    assert [row["return"] for row in rows] == [Decimal("0.02"), Decimal("0"), Decimal("0.01")]
    assert discovery_score(row["return"] for row in rows) == pytest.approx((1.02 * 1.0 * 1.01) ** (1 / 3) - 1, abs=1e-12)


def test_block_returns_equal_calendar_months_for_a_book_that_trades_every_month():
    rng = random.Random(3)
    stamp = _dt(2016, 12, 20)
    value = Decimal("10000")
    points = [(stamp, value)]
    while stamp < _dt(2017, 6, 2):
        stamp += timedelta(hours=rng.randint(3, 40))
        value = (value * (Decimal(1) + Decimal(rng.randint(-40, 45)) / Decimal(10000))).quantize(Decimal("0.00000001"))
        points.append((stamp, value))
    curve = _curve(points)
    months = eligible_months(None, _dt(2017, 1, 1), _dt(2017, 5, 31, 23, 59, 59))
    rows = eligible_month_returns(*curve, months)
    legacy = {(row["year"], row["month"]): row["return"] for row in monthly_returns([p[0] for p in points][1:], [p[1] for p in points][1:], Decimal("10000"))}
    # Every month but the last is an ordinary calendar month. The last one also holds the tail.
    for row in rows[:-1]:
        assert row["return"] == legacy[(row["year"], row["month"])]
    assert rows[-1]["end_ticks"] == int(curve[1][-1])


def test_score_is_one_pooled_number_and_gates_read_the_folds():
    folds = [
        _fold("f2017_2018", [0.02, 0.01], years=(2017, 2018)),
        _fold("f2019_2020", [0.03, -0.005], years=(2019, 2020)),
        _fold("f2021_2023", [0.01, 0.02, 0.015], years=(2021, 2022, 2023)),
    ]
    verdict = assess_folds(folds, m1_unresolved=0)
    pooled = [0.02, 0.01, 0.03, -0.005, 0.01, 0.02, 0.015]
    expected = math.exp(sum(math.log1p(value) for value in pooled) / len(pooled)) - 1
    assert verdict.status == QUALIFIED and verdict.qualified
    assert verdict.score == pytest.approx(expected, abs=1e-12)
    assert verdict.selection_score == verdict.score
    assert verdict.eligible_months == 7
    assert verdict.objective == OBJECTIVE_ID
    assert verdict.meets_target is (expected >= SCORE_TARGET)
    # The retired rank, median fold value minus half the dispersion, is a different number.
    fold_values = [fold.geometric_monthly for fold in folds]
    assert abs((float(np.median(fold_values)) - 0.5 * float(np.std(fold_values))) - verdict.score) > 1e-4
    assert not hasattr(verdict, "raw_rank")


def test_gates_disqualify_without_erasing_the_score():
    good = [_fold("a", [0.02, 0.02], years=(2017, 2018)), _fold("b", [0.01, 0.01], years=(2019, 2020)), _fold("c", [0.015] * 3, years=(2021, 2022, 2023))]
    base = assess_folds(good, m1_unresolved=0)
    assert base.qualified

    losing_fold = [good[0], _fold("b", [0.01, -0.03], years=(2019, 2020)), good[2]]
    verdict = assess_folds(losing_fold, m1_unresolved=0)
    assert verdict.status == UNQUALIFIED and "nonpositive_geo:b" in verdict.reasons
    assert verdict.score is not None and verdict.selection_score is None

    # Drawdown is a gate on the recorded path. Same returns, same score.
    deep = [good[0], replace(good[1], max_drawdown=0.0975), good[2]]
    verdict = assess_folds(deep, m1_unresolved=0)
    assert verdict.status == UNQUALIFIED and verdict.reasons == ["drawdown:b"]
    assert verdict.score == base.score
    assert assess_folds([good[0], replace(good[1], max_drawdown=0.08), good[2]], m1_unresolved=0).qualified

    verdict = assess_folds(good, m1_unresolved=2)
    assert verdict.status == UNQUALIFIED and verdict.reasons == ["m1_stop_unresolved:2"]
    assert verdict.score == base.score

    # The stop check not having run is not the same as it having passed.
    verdict = assess_folds(good)
    assert not verdict.qualified and verdict.reasons == ["m1_stop_check_not_run"]

    two_years = [_fold("a", [0.02], years=(2017,)), _fold("b", [0.01], years=(2017,)), _fold("c", [0.01], years=(2018,))]
    assert "insufficient_years" in assess_folds(two_years, m1_unresolved=0).reasons


def test_too_few_trades_has_no_score_and_is_never_zero():
    thin = [_fold("a", [0.02, 0.02]), _fold("b", [0.01, 0.01], trades=20, years=(2019, 2020), per_year={2019: 9, 2020: 11}), _fold("c", [0.01] * 3, years=(2021, 2022, 2023))]
    verdict = assess_folds(thin, m1_unresolved=0)
    assert verdict.status == INSUFFICIENT_EVIDENCE
    assert verdict.score is None and verdict.selection_score is None
    assert "trades_per_year:2019" in verdict.reasons

    # A book that never traded has flat months. That is an empty book, not a 0.0 strategy.
    empty = [_fold("a", [0.0, 0.0], trades=0, years=()), _fold("b", [0.0, 0.0], trades=0, years=()), _fold("c", [0.0] * 3, trades=0, years=())]
    verdict = assess_folds(empty, m1_unresolved=0)
    assert verdict.status == INSUFFICIENT_EVIDENCE and verdict.score is None
    assert assess_folds([], m1_unresolved=0).status == INSUFFICIENT_EVIDENCE

    with pytest.raises(ValueError):
        assess_folds([FoldMetrics("a", True, 0.01, 0.02, 30, {2017})], m1_unresolved=0)
    with pytest.raises(ValueError):
        FoldMetrics("a", True, 0.5, 0.02, 30, {2017}, eligible_returns=[0.01, 0.01])


def test_drawdown_is_recorded_and_does_not_freeze_the_book():
    # 5% risk a trade. Two stops take the book to 9025 (9.75% down), then a 3R win.
    #   A: 500000 units, -0.0010 -> -500    -> 9500
    #   B: 475000 units, -0.0010 -> -475    -> 9025
    #   C: 451250 units, +0.0030 -> +1353.75 -> 10378.75
    start = _dt(2019, 3, 4, 15, 0)
    step = timedelta(minutes=5)
    tape = pd.DataFrame([
        _bar(start, "1.0998"),
        _bar(start + step, "1.0998", low="1.0985"),
        _bar(start + 2 * step, "1.0998"),
        _bar(start + 3 * step, "1.0998", low="1.0985"),
        _bar(start + 4 * step, "1.0998"),
        _bar(start + 5 * step, "1.0998", high="1.1040"),
        _bar(start + 6 * step, "1.0998"),
    ])
    intents = [_intent(start, 1, strategy="A"), _intent(start + 2 * step, 1, strategy="B"), _intent(start + 4 * step, 1, strategy="C")]
    shape = dict(risk_fraction=Decimal("0.05"), margin_rate=Decimal("0"), **NO_COST)
    unhalted = simulate(tape, intents, SimConfig(max_drawdown=DISCOVERY_CONFIG.max_drawdown, **shape))
    halted = simulate(tape, intents, SimConfig(max_drawdown=Decimal("0.08"), **shape))

    assert [trade.pnl for trade in unhalted.trades] == [Decimal("-500"), Decimal("-475"), Decimal("1353.75")]
    assert unhalted.final_equity == Decimal("10378.75")
    # The low is marked while C is open: 9025 less the 2 pip spread on 451250 units = 8934.75.
    assert unhalted.max_drawdown == Decimal("0.106525")
    # With the halt the third order is refused and the frozen book is all that is left.
    assert len(halted.trades) == 2 and halted.final_equity == Decimal("9025")
    assert [item.reason for item in halted.rejections] == ["RISK_LIMIT"]
    assert halted.max_drawdown == Decimal("0.0975")

    metrics = fold_metrics_from_result("f", unhalted, [(2019, 3)])
    assert metrics.eligible_returns == [pytest.approx(0.037875, abs=1e-12)]
    assert metrics.max_drawdown == pytest.approx(0.106525)
    frozen = fold_metrics_from_result("f", halted, [(2019, 3)])
    assert frozen.eligible_returns == [pytest.approx(-0.0975, abs=1e-12)]

    # On a book with enough trades the 10.65% path is unqualified and still scores +3.7875%.
    path = [
        FoldMetrics(name, True, None, 0.106525, 30, set(years), eligible_returns=[0.037875], trades_by_year={years[0]: 30})
        for name, years in (("a", (2017,)), ("b", (2019,)), ("c", (2021,)))
    ]
    verdict = assess_folds(path, m1_unresolved=0)
    assert verdict.status == UNQUALIFIED and verdict.reasons == ["drawdown:a", "drawdown:b", "drawdown:c"]
    assert verdict.score == pytest.approx(0.037875, abs=1e-12)


def test_discovery_config_is_the_documented_cost_model():
    assert DISCOVERY_CONFIG.slippage_pips == Decimal("0.1")
    assert DISCOVERY_CONFIG.risk_fraction == Decimal("0.0025")
    assert DISCOVERY_CONFIG.financing_long_annual == Decimal("0.06") and DISCOVERY_CONFIG.financing_short_annual == Decimal("0.02")
    assert DISCOVERY_CONFIG.max_drawdown == Decimal("1")
    assert cost_model_id(DISCOVERY_CONFIG) == cost_model_id(SimConfig(max_drawdown=Decimal("1")))
    # Any cheaper cost setting is a different cost model and cannot share a ledger.
    assert cost_model_id(replace(DISCOVERY_CONFIG, slippage_pips=Decimal("0"))) != cost_model_id(DISCOVERY_CONFIG)
    assert cost_model_id(replace(DISCOVERY_CONFIG, financing_long_annual=Decimal("0"))) != cost_model_id(DISCOVERY_CONFIG)
    assert cost_model_id(SimConfig()) != cost_model_id(DISCOVERY_CONFIG)


# ----- seed rule -------------------------------------------------------------


def _ledger(path, cost_model="cost-a", objective=OBJECTIVE_ID):
    return Ledger(path, evaluator_version="1.3.0", config_hash="c", data_hash="d", seed=17, objective=objective, cost_model=cost_model)


def _payload(digest, score, *, slice_key="month:1", family="momentum", timeframe="M5", qualified=False, status=None, cost_model="cost-a", objective=OBJECTIVE_ID):
    if status is None:
        status = INSUFFICIENT_EVIDENCE if score is None else (QUALIFIED if qualified else UNQUALIFIED)
    return {
        "candidate_hash": digest, "objective": objective, "cost_model": cost_model, "score": score, "status": status, "qualified": qualified,
        "slice": slice_key, "calendar": {"month": 1}, "timeframe": timeframe, "family": family,
        "params": {"lookback": 12, "threshold_pips": 2}, "stop_pips": 10, "reward_risk": "1.5", "hold": 240, "direction": "both",
    }


def _store(ledger, payload):
    ledger.start(payload["candidate_hash"], payload["family"], payload["params"], None, "specialist", 17, slice_key=payload["slice"], timeframe=payload["timeframe"], origin="coverage")
    moved = ledger.record_scored(payload)
    ledger.complete(payload["candidate_hash"], payload, 0.1)
    return moved


def test_best_so_far_moves_only_on_a_strictly_higher_score(tmp_path):
    ledger = _ledger(tmp_path / "l.sqlite")
    assert ledger.offer_best("month:1", SCOPE_SLICE, "a", -0.02) is True
    assert ledger.offer_best("month:1", SCOPE_SLICE, "b", -0.03) is False
    assert ledger.offer_best("month:1", SCOPE_SLICE, "c", -0.02) is False  # a tie does not move it
    assert ledger.best("month:1")["candidate_hash"] == "a"
    assert ledger.offer_best("month:1", SCOPE_SLICE, "d", 0.004) is True
    assert ledger.best("month:1")["candidate_hash"] == "d" and ledger.best("month:1")["score"] == 0.004
    # No score, or a score that is not a number, never holds a record.
    assert ledger.offer_best("month:1", SCOPE_SLICE, "e", None) is False
    assert ledger.offer_best("month:1", SCOPE_SLICE, "f", float("nan")) is False
    # Another slice has its own record.
    assert ledger.best("weekday:2") is None
    assert ledger.offer_best("weekday:2", SCOPE_SLICE, "w", -0.5) is True
    history = ledger.conn.execute("SELECT candidate_hash, score, previous_hash, previous_score FROM best_history WHERE slice_key='month:1' ORDER BY id").fetchall()
    assert history == [("a", -0.02, None, None), ("d", 0.004, "a", -0.02)]
    ledger.close()

    again = _ledger(tmp_path / "l.sqlite")
    assert again.best("month:1")["candidate_hash"] == "d"
    assert again.offer_best("month:1", SCOPE_SLICE, "g", 0.0039) is False
    again.close()

    # The same file cannot be continued under another cost model or objective.
    with pytest.raises(IncompatibleResume):
        _ledger(tmp_path / "l.sqlite", cost_model="cost-b")
    with pytest.raises(IncompatibleResume):
        _ledger(tmp_path / "l.sqlite", objective="another_score")
    unpinned = Ledger(tmp_path / "u.sqlite", evaluator_version="1.3.0", config_hash="c", data_hash="d", seed=17)
    with pytest.raises(IncompatibleResume):
        unpinned.offer_best("month:1", SCOPE_SLICE, "a", 0.1)
    unpinned.close()


def test_seeds_are_only_incumbents_scored_under_this_objective(tmp_path):
    ledger = _ledger(tmp_path / "l.sqlite")
    assert ledger.seeds("month:1") == []
    _store(ledger, _payload("aaa", -0.010))
    # An empty book: no score. It is stored, and it is never a best or a seed.
    moved = _store(ledger, _payload("bbb", None))
    assert not any(moved.values())
    # A row in the retired format: a raw_rank of 0.0 and a slice_monthly, but no V1.3 score.
    ledger.start("old", "momentum", {"lookback": 2, "threshold_pips": 0}, None, "specialist", 17, slice_key="month:1", timeframe="M5")
    ledger.complete("old", {"raw_rank": 0.0, "slice_monthly": 0.5, "calendar": {"month": 1}, "qualified": False}, 0.1)
    assert [seed["candidate_hash"] for seed in ledger.seeds("month:1")] == ["aaa"]

    # A better trial of the same lineage takes the parent's place. The parent stops being a seed.
    moved = _store(ledger, _payload("ccc", -0.005))
    assert moved["lineage"] and moved["slice"]
    assert [seed["candidate_hash"] for seed in ledger.seeds("month:1")] == ["ccc"]
    # A worse trial of that lineage changes nothing.
    assert not _store(ledger, _payload("ddd", -0.007))["lineage"]
    assert [seed["candidate_hash"] for seed in ledger.seeds("month:1")] == ["ccc"]

    # Other lineages of the slice are seeds of their own, best first.
    _store(ledger, _payload("eee", -0.020, family="rsi"))
    _store(ledger, _payload("fff", 0.002, family="breakout", qualified=True))
    seeds = ledger.seeds("month:1")
    assert [seed["candidate_hash"] for seed in seeds] == ["fff", "ccc", "eee"]
    assert [seed["qualified"] for seed in seeds] == [True, False, False]
    assert ledger.best("month:1", SCOPE_SLICE_QUALIFIED)["candidate_hash"] == "fff"
    assert ledger.best("month:1", lineage_scope("M5", "breakout", qualified=True))["candidate_hash"] == "fff"
    assert ledger.seeds("month:2") == []
    assert all(seed["metrics"]["objective"] == OBJECTIVE_ID and seed["score"] is not None for seed in seeds)

    # A result scored under other rules cannot be written into this ledger at all.
    ledger.start("zzz", "momentum", {"lookback": 3, "threshold_pips": 0}, None, "specialist", 17)
    with pytest.raises(IncompatibleResume):
        ledger.complete("zzz", _payload("zzz", 0.9, objective="median_minus_half_dispersion"), 0.1)
    with pytest.raises(IncompatibleResume):
        ledger.complete("zzz", _payload("zzz", 0.9, cost_model="no-slippage"), 0.1)
    ledger.close()


def test_a_child_is_adopted_only_when_it_beats_its_parent_on_the_same_slice_and_costs():
    from atlas.local_research.search import adopt_child

    parent = _payload("p", -0.004)
    assert adopt_child(parent, _payload("c", -0.003)) is True
    assert adopt_child(parent, _payload("c", -0.004)) is False
    assert adopt_child(parent, _payload("c", -0.005)) is False
    assert adopt_child(parent, _payload("c", None)) is False
    assert adopt_child(_payload("p", None), _payload("c", 0.5)) is False
    assert adopt_child(parent, _payload("c", 0.5, slice_key="month:2")) is False
    assert adopt_child(parent, _payload("c", 0.5, cost_model="no-slippage")) is False
    assert adopt_child(parent, _payload("c", 0.5, objective="median_minus_half_dispersion")) is False


def test_search_refines_only_from_scored_seeds(tmp_path):
    from atlas.local_research.evaluate import make_candidate
    from atlas.local_research.search import coverage_design, neighbors
    from atlas.local_research.service import SearchPlan

    ledger = _ledger(tmp_path / "l.sqlite")
    plan = SearchPlan(ledger, timeframes=("M5", "H1"), seed=17)
    calendar = {"month": 1}
    # Empty books and retired rows give the search nothing to climb from.
    empty = make_candidate("momentum", "M5", {"lookback": 30, "threshold_pips": 9}, calendar, stop_pips=10, reward_risk="1.5", hold=240)
    _store(ledger, {**empty, "objective": OBJECTIVE_ID, "cost_model": "cost-a", "score": None, "status": INSUFFICIENT_EVIDENCE, "qualified": False})
    assert plan.refine(calendar, ("M5",), set()) == []

    parent = make_candidate("momentum", "M5", {"lookback": 12, "threshold_pips": 2}, calendar, stop_pips=10, reward_risk="1.5", hold=240)
    _store(ledger, {**parent, "objective": OBJECTIVE_ID, "cost_model": "cost-a", "score": -0.01, "status": UNQUALIFIED, "qualified": False})
    proposals = plan.refine(calendar, ("M5",), set())
    assert proposals and {item.origin for item in proposals} == {"refine"}
    assert {item.parent_hash for item in proposals} == {parent["candidate_hash"]}
    assert {item.parent_score for item in proposals} == {-0.01}
    assert {item.candidate["candidate_hash"] for item in proposals} == {item["candidate_hash"] for item in neighbors(parent)}
    for item in proposals:
        child = item.candidate
        assert (child["slice"], child["timeframe"], child["family"]) == ("month:1", "M5", "momentum")
    # Timeframes that are not being searched yet are left alone.
    assert plan.refine(calendar, ("H1",), set()) == []

    # Each neighbour moves exactly one knob. Each knob is stepped in both directions.
    changed = []
    for child in neighbors(parent):
        knobs = [name for name in ("stop_pips", "reward_risk", "hold", "direction") if child[name] != parent[name]]
        knobs += [f"param:{name}" for name in parent["params"] if child["params"][name] != parent["params"][name]]
        assert len(knobs) == 1
        changed.append((knobs[0], child[knobs[0]] if not knobs[0].startswith("param:") else child["params"][knobs[0][6:]]))
    assert ("stop_pips", 8) in changed and ("stop_pips", 15) in changed
    assert ("reward_risk", "1.0") in changed and ("reward_risk", "2.0") in changed
    assert ("hold", 120) in changed and ("hold", 480) in changed
    assert ("direction", "long") in changed and ("direction", "short") in changed
    # lookback 12 with steps 8 and 24: 4, 20, 36, and 12-24 clamped to the lower bound 2.
    assert {value for name, value in changed if name == "param:lookback"} == {2, 4, 20, 36}
    # threshold 2 with steps 2 and 5: 0, 4, 7 (2-5 clamps to 0, which is already there).
    assert {value for name, value in changed if name == "param:threshold_pips"} == {0, 4, 7}

    # Coverage is the same list on every run, inside the timeframe's starting shape.
    first = coverage_design(calendar, "M5", "rsi", seed=17)
    assert [item["candidate_hash"] for item in first] == [item["candidate_hash"] for item in coverage_design(calendar, "M5", "rsi", seed=17)]
    assert {item["direction"] for item in first} == {"both", "long", "short"}
    assert all(item["stop_pips"] in (5, 8, 10, 15, 20, 30) and item["hold"] in (30, 60, 120, 240, 480) for item in first)
    ledger.close()


def test_candidate_id_records_the_timeframe_and_m1_is_refused():
    from atlas.atlas_core.instruments import TimeframeError
    from atlas.local_research.dsl import SpecError
    from atlas.local_research.evaluate import make_candidate

    shape = dict(stop_pips=30, reward_risk="2.0", hold=1440)
    params = {"lookback": 20}
    ids = {make_candidate("breakout", timeframe, params, {"weekday": 1}, **shape)["candidate_hash"] for timeframe in ("M5", "M15", "M30", "H1", "H4", "D")}
    assert len(ids) == 6
    assert make_candidate("breakout", "D1", params, {"weekday": 1}, **shape)["timeframe"] == "D"
    with pytest.raises(TimeframeError):
        make_candidate("breakout", "M1", params, {"weekday": 1}, **shape)
    both = make_candidate("breakout", "H1", params, {"weekday": 1}, **shape)
    assert make_candidate("breakout", "H1", params, {"weekday": 1}, direction="long", **shape)["candidate_hash"] != both["candidate_hash"]
    with pytest.raises(SpecError):
        make_candidate("breakout", "H4", params, {"weekday": 1}, stop_pips=30, reward_risk="2.0", hold=120)  # shorter than one H4 bar
    with pytest.raises(SpecError):
        make_candidate("breakout", "H1", params, {"weekday": 1, "month": 2}, **shape)


def test_live_ledger_on_google_drive_is_refused(tmp_path):
    for path in ("/content/drive/MyDrive/atlas/research/discovery/discovery_v13.sqlite", "G:/My Drive/atlas/ledger.sqlite"):
        with pytest.raises(LedgerLocationError):
            _ledger(path)
    _ledger(tmp_path / "local.sqlite").close()


# ----- M1 stop comparison ----------------------------------------------------


START = _dt(2019, 3, 5, 10, 0)
M5 = timedelta(minutes=5)


def _m1(rows):
    """M1 index from (minute offset from START, bid low, ask high)."""
    times = np.asarray([ns(START + timedelta(minutes=offset)) for offset, _, _ in rows], dtype=np.int64)
    return times, price_ticks([low for _, low, _ in rows]), price_ticks([high for _, _, high in rows])


def _flat_m1(minutes, bid="1.1000", ask="1.1002"):
    return [(minute, float(bid), float(ask)) for minute in minutes]


def test_trade_carries_the_stop_and_target_the_kernel_used():
    tape = pd.DataFrame([_bar(START, "1.1000"), _bar(START + M5, "1.1000", low="1.0980"), _bar(START + 2 * M5, "1.1000")])
    config = SimConfig(slippage_pips=Decimal("0.1"), financing_long_annual=Decimal("0"), financing_short_annual=Decimal("0"), max_drawdown=Decimal("1"))
    for engine in ("reference", "numba"):
        long_trade = simulate(tape, [_intent(START, 1)], config, engine=engine).trades[0]
        # Filled at the ask plus 0.1 pip: 1.1002 + 0.00001. The stop hangs off that fill.
        assert long_trade.entry_price == Decimal("1.10021")
        assert long_trade.stop_price == Decimal("1.09921")
        assert long_trade.target_price == Decimal("1.10321")
        assert long_trade.exit_reason == "stop" and long_trade.exit_price == Decimal("1.0992")
        assert long_trade.exit_time == START + M5 and long_trade.exit_bar_close == START + 2 * M5
        assert long_trade.decision_time == START
        short_trade = simulate(tape, [_intent(START, -1, target=None, hold_minutes=5)], config, engine=engine).trades[0]
        assert short_trade.exit_reason == "time"
        assert short_trade.entry_price == Decimal("1.09999")
        assert short_trade.stop_price == Decimal("1.10099")
        assert short_trade.target_price is None


def test_stop_late_in_the_exit_bar_is_confirmed():
    # Long from 1.1002, stop 1.0992. The M5 bar that opens 10:05 trades down to 1.0990.
    tape = pd.DataFrame([_bar(START, "1.1000"), _bar(START + M5, "1.1000", low="1.0990"), _bar(START + 2 * M5, "1.1000")])
    trade = simulate(tape, [_intent(START, 1)], SimConfig(**NO_COST)).trades[0]
    assert trade.exit_reason == "stop" and trade.stop_price == Decimal("1.0992")
    # On M1 the stop is only touched in the fourth minute of that bar, 10:08.
    rows = _flat_m1(range(0, 5)) + [(5, 1.0996, 1.1002), (6, 1.0996, 1.1002), (7, 1.0996, 1.1002), (8, 1.0990, 1.1002), (9, 1.0995, 1.1002)]
    times, lows, highs = _m1(rows)
    check = verify_stops([trade], times, lows, highs)
    assert (check.confirmed_stops, check.unresolved) == (1, 0)

    # The retired check looked from the entry to the exit bar's open and its first minute only.
    stop = float(trade.entry_price) - 0.001
    old_window = (times >= ns(trade.entry_time)) & (times <= ns(trade.exit_time))
    assert not np.any(lows[old_window] / 1e8 <= stop)  # it saw no touch and called this stop a disagreement


def test_a_dip_after_a_time_exit_is_not_a_missed_stop():
    # Held 5 minutes. The position is closed at the 10:05 open; the dip comes inside that bar.
    tape = pd.DataFrame([_bar(START, "1.1000"), _bar(START + M5, "1.1000", low="1.0980"), _bar(START + 2 * M5, "1.1000")])
    trade = simulate(tape, [_intent(START, 1, hold_minutes=5)], SimConfig(**NO_COST)).trades[0]
    assert trade.exit_reason == "time" and trade.exit_time == START + M5
    times, lows, highs = _m1(_flat_m1(range(0, 5)) + [(5, 1.0980, 1.1002), (6, 1.0980, 1.1002)])
    check = verify_stops([trade], times, lows, highs)
    assert (check.confirmed_clear, check.missed_stops, check.unresolved) == (1, 0, 0)


def test_gap_stop_is_confirmed_by_the_first_minute_of_the_gap_bar():
    tape = pd.DataFrame([_bar(START, "1.1000"), _bar(START + M5, "1.0950", low="1.0945"), _bar(START + 2 * M5, "1.0950")])
    trade = simulate(tape, [_intent(START, 1)], SimConfig(**NO_COST)).trades[0]
    assert trade.exit_reason == "gap_stop" and trade.exit_price == Decimal("1.0950")
    times, lows, highs = _m1(_flat_m1(range(0, 5)) + [(5, 1.0945, 1.0952)])
    assert verify_stops([trade], times, lows, highs).confirmed_stops == 1


def test_a_stop_the_candles_missed_is_unresolved_and_the_score_survives():
    # The M5 tape shows a clean run to the target. M1 shows the stop was hit first.
    tape = pd.DataFrame([_bar(START, "1.1000"), _bar(START + M5, "1.1000", high="1.1040", low="1.0995"), _bar(START + 2 * M5, "1.1040")])
    trade = simulate(tape, [_intent(START, 1)], SimConfig(**NO_COST)).trades[0]
    assert trade.exit_reason == "target"
    times, lows, highs = _m1(_flat_m1(range(0, 2)) + [(2, 1.0990, 1.1002)] + _flat_m1(range(3, 10)))
    check = verify_stops([trade], times, lows, highs)
    assert (check.missed_stops, check.unresolved) == (1, 1)
    # A touch at exactly the stop price counts.
    exact = _m1(_flat_m1(range(0, 2)) + [(2, 1.0992, 1.1002)] + _flat_m1(range(3, 10)))
    assert verify_stops([trade], *exact).missed_stops == 1
    just_above = _m1(_flat_m1(range(0, 2)) + [(2, 1.09921, 1.1002)] + _flat_m1(range(3, 10)))
    assert verify_stops([trade], *just_above).confirmed_clear == 1

    folds = [_fold("a", [0.02, 0.02]), _fold("b", [0.01, 0.01], years=(2019, 2020)), _fold("c", [0.01] * 3, years=(2021, 2022, 2023))]
    verdict = assess_folds(folds, m1_unresolved=check.unresolved)
    assert verdict.status == UNQUALIFIED and verdict.reasons == ["m1_stop_unresolved:1"]
    assert verdict.score == assess_folds(folds, m1_unresolved=0).score


def test_a_stop_m1_does_not_show_is_counted_but_does_not_disqualify():
    tape = pd.DataFrame([_bar(START, "1.1000"), _bar(START + M5, "1.1000", low="1.0990"), _bar(START + 2 * M5, "1.1000")])
    trade = simulate(tape, [_intent(START, 1)], SimConfig(**NO_COST)).trades[0]
    times, lows, highs = _m1(_flat_m1(range(0, 10), bid="1.0996"))
    check = verify_stops([trade], times, lows, highs)
    assert (check.unconfirmed_stops, check.unresolved) == (1, 0)


def test_short_stops_read_ask_highs_and_long_stops_read_bid_lows():
    # Short from the bid 1.1000, stop at 1.1010 on the ask, target 1.0970 on the ask.
    tape = pd.DataFrame([_bar(START, "1.1000"), _bar(START + M5, "1.1000", low="1.0960"), _bar(START + 2 * M5, "1.0960")])
    trade = simulate(tape, [_intent(START, -1)], SimConfig(**NO_COST)).trades[0]
    assert trade.exit_reason == "target" and trade.stop_price == Decimal("1.1010")
    # Bid lows far below any price must not matter to a short. Ask highs stay under the stop.
    low_bids = _m1([(minute, 1.0000, 1.1005) for minute in range(0, 10)])
    assert verify_stops([trade], *low_bids).confirmed_clear == 1
    high_ask = _m1([(minute, 1.0990, 1.1010 if minute == 3 else 1.1005) for minute in range(0, 10)])
    assert verify_stops([trade], *high_ask).missed_stops == 1

    # A long ignores ask highs.
    long_tape = pd.DataFrame([_bar(START, "1.1000"), _bar(START + M5, "1.1000", high="1.1040", low="1.0995"), _bar(START + 2 * M5, "1.1040")])
    long_trade = simulate(long_tape, [_intent(START, 1)], SimConfig(**NO_COST)).trades[0]
    high_asks = _m1([(minute, 1.0995, 1.5000) for minute in range(0, 10)])
    assert verify_stops([long_trade], *high_asks).confirmed_clear == 1


def test_missing_m1_bars_and_missing_stop_prices():
    tape = pd.DataFrame([_bar(START, "1.1000"), _bar(START + M5, "1.1000", high="1.1040", low="1.0995"), _bar(START + 2 * M5, "1.1040")])
    target_trade = simulate(tape, [_intent(START, 1)], SimConfig(**NO_COST)).trades[0]
    elsewhere = _m1(_flat_m1(range(600, 610)))
    check = verify_stops([target_trade], *elsewhere)
    assert (check.unverified, check.unresolved) == (1, 1)
    stop_tape = pd.DataFrame([_bar(START, "1.1000"), _bar(START + M5, "1.1000", low="1.0990"), _bar(START + 2 * M5, "1.1000")])
    stop_trade = simulate(stop_tape, [_intent(START, 1)], SimConfig(**NO_COST)).trades[0]
    check = verify_stops([stop_trade], *elsewhere)
    assert (check.unconfirmed_stops, check.unresolved) == (1, 0)
    assert verify_stops([], *elsewhere) == StopCheck()
    total = verify_stops([target_trade], *elsewhere) + verify_stops([stop_trade], *elsewhere)
    assert (total.trades, total.unresolved) == (2, 1)
    assert total.as_dict()["unresolved"] == 1

    # A trade that did not come out of the simulator has no stop price to compare.
    bare = Trade("s", 1, 1000, START, START + M5, Decimal("1.1002"), Decimal("1.0992"), Decimal("-1"), Decimal("0"), Decimal("0"), "stop")
    with pytest.raises(ValueError):
        verify_stops([bare], *elsewhere)


# ----- the simulator is unchanged where it counts ----------------------------


def _random_tape(seed, bars, start=_dt(2019, 3, 4, 0, 0)):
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
            "bid_o": opened, "bid_h": max(moves), "bid_l": min(moves), "bid_c": price,
            "ask_o": opened + spread, "ask_h": max(moves) + spread, "ask_l": min(moves) + spread, "ask_c": price + spread,
            "complete": True,
        })
    return pd.DataFrame(rows)


def test_reference_and_numba_agree_with_costs_financing_and_the_new_fields():
    tape = _random_tape(11, 2600)
    rng = random.Random(5)
    intents = []
    for index in range(90):
        when = tape["close_time"].iloc[rng.randrange(0, 2500)].to_pydatetime()
        intents.append(_intent(when, rng.choice([-1, 1]), stop=rng.choice(["0.0005", "0.0010", "0.0020"]), target=rng.choice(["0.0010", "0.0030", None]), hold_minutes=rng.choice([30, 120, 600, 3000]), strategy=f"s{index}"))
    # The discovery cost model, then a book that hits a 3% entry halt and is liquidated or refused.
    for config, least in ((DISCOVERY_CONFIG, 20), (SimConfig(risk_fraction=Decimal("0.02"), max_drawdown=Decimal("0.03")), 2)):
        left = simulate(tape, intents, config, engine="reference")
        right = simulate(tape, intents, config, engine="numba")
        assert len(left.trades) > least
        assert left.trades == right.trades
        if least == 20:
            assert any(trade.financing > 0 for trade in left.trades)
            assert {trade.exit_reason for trade in left.trades} >= {"stop", "target", "time"}
        assert [(item.strategy_id, item.reason) for item in left.rejections] == [(item.strategy_id, item.reason) for item in right.rejections]
        assert np.array_equal(left.curve_ns, right.curve_ns) and np.array_equal(left.curve_ticks, right.curve_ticks)
        assert left.max_drawdown == right.max_drawdown and left.final_equity == right.final_equity
        # A prepared tape is the same tape.
        prepared = simulate(prepare_tape(tape), intents, config, engine="numba")
        assert prepared.trades == right.trades and np.array_equal(prepared.curve_ticks, right.curve_ticks)
        # The frame view of the curve is the arrays, point for point.
        frame = right.equity_curve
        assert len(frame) == len(right.curve_ns)
        assert frame["equity"].iloc[0] == config.starting_equity and frame["equity"].iloc[-1] == right.final_equity
        assert frame["time"].iloc[0] == tape["open_time"].iloc[0]
        for trade in left.trades:
            distance = next(item.stop_distance for item in intents if item.strategy_id == trade.strategy_id)
            assert trade.stop_price == trade.entry_price - trade.direction * distance
            assert trade.exit_time <= trade.exit_bar_close and trade.decision_time <= trade.entry_time
    assert any(item.reason == "RISK_LIMIT" for item in left.rejections)


def test_drawdown_is_exact():
    def plain(ticks, initial):
        peak, worst = initial, Decimal(0)
        for equity in ticks:
            peak = max(peak, equity)
            if peak > 0:
                worst = max(worst, Decimal(peak - equity) / Decimal(peak))
        return worst

    rng = random.Random(9)
    for _ in range(40):
        ticks = [10**12]
        for _ in range(rng.randint(1, 400)):
            ticks.append(max(1, ticks[-1] + rng.randint(-4 * 10**9, 4 * 10**9)))
        assert _drawdown(np.asarray(ticks, dtype=np.int64), ticks[0]) == plain(ticks, ticks[0])
    assert _drawdown(np.asarray([10**12, 10**12], dtype=np.int64), 10**12) == Decimal(0)
    assert _drawdown(np.asarray([10**12, 9 * 10**11, 9 * 10**11, 10**12], dtype=np.int64), 10**12) == Decimal("0.1")
