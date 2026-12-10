"""V2.0.24: direct barrier research. Stops, targets and holds set independently, the cost split, matched random entries, counting.

Synthetic tapes only. Nothing here reads the data snapshot or the project's research folders.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from test_v15_book import _dt, _hourly, _m1_of, _tape

from atlas.atlas_core import kernel, simulator_numba
from atlas.atlas_core.accounting import EXPERIMENT_LOG, KINDS, SCREEN_LOG, research_count
from atlas.atlas_core.protected import is_protected
from atlas.atlas_core.rewards import (
    ALLOWED_HOLD_MINUTES,
    ALLOWED_REWARD_RISKS,
    ALLOWED_STOP_PIPS,
    HOLD_MINUTES,
    RANGE_STOPS,
    REWARD_RISKS,
    STOP_PIPS,
    execution_template,
)
from atlas.atlas_core.splits import Fold
from atlas.local_research.evaluate import TAIL_DAYS, DiscoveryContext, make_candidate
from atlas.research_engine import barriers
from atlas.research_engine import engine as engine_module
from atlas.research_engine.barriers import Block, Geometry, Signal, Tapes, bar_keys, candidate_entries, classify, random_entries, run_block, run_entries, trade_table


@pytest.fixture(scope="module")
def market():
    """A market that drifts up a little, in three separate periods of two months, with hourly bars."""
    chunks = [_tape(80 + index, 70 * 288, _dt(year, 1, 10), drift=1) for index, year in enumerate((2019, 2020, 2021))]
    tape = pd.concat(chunks, ignore_index=True)
    periods = tuple(Fold(f"s{year}", _dt(year, 1, 31, 23, 59, 59), _dt(year, 2, 1), _dt(year, 3, 10, 23, 59, 59)) for year in (2019, 2020, 2021))
    return DiscoveryContext({"M5": tape, "H1": _hourly(tape)}, tape, m1=_m1_of(tape), folds=periods)


def test_stop_reward_and_hold_are_set_independently_and_old_grids_are_unchanged():
    # The search's own grids keep every value they had, so every earlier variant keeps its id and its exit.
    assert STOP_PIPS == (5, 8, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360) and REWARD_RISKS == ("1.0", "1.5", "2.0", "3.0")
    assert HOLD_MINUTES == (30, 60, 120, 240, 480, 960, 1440, 2880, 5760, 7200, 14400) and RANGE_STOPS == (0, 10, 15, 20, 30)
    assert {50, 75, 100, 150, 200} <= set(ALLOWED_STOP_PIPS) and {"2.5", "4.0", "5.0"} <= set(ALLOWED_REWARD_RISKS) and {4320, 10080, 20160} <= set(ALLOWED_HOLD_MINUTES)
    assert TAIL_DAYS * 1440 > max(ALLOWED_HOLD_MINUTES) + 4 * 1440
    # The owner's example: a 75 pip stop with targets of 75, 112.5, 150, 225, 300 and 375 pips, the stop never moving.
    targets = {ratio: execution_template(75, ratio) for ratio in ("1.0", "1.5", "2.0", "3.0", "4.0", "5.0")}
    assert {ratio: item["stop"] for ratio, item in targets.items()} == dict.fromkeys(targets, "0.0075")
    assert [item["target"] for item in targets.values()] == ["0.0075", "0.01125", "0.015", "0.0225", "0.03", "0.0375"]
    week = [g for g in barriers.plan_geometries("H4") if g.hold == 10080 and g.stop_pips == 75 and not g.range_stop]
    assert [g.reward_risk for g in week] == list(barriers.ALL_RATIOS)
    for timeframe in barriers.PLANS:
        geometries = barriers.plan_geometries(timeframe)
        assert len(geometries) == len(set(geometries)) <= 60
        for geometry in geometries:
            if not geometry.range_stop:
                assert geometry.stop_pips * float(geometry.reward_risk) <= barriers.target_cap(geometry.hold) + 1e-9
            # At every (stop, hold) the ratios differ and the stop is the same: nothing is confounded.
            same = [g for g in geometries if (g.stop_pips, g.hold, g.range_stop) == (geometry.stop_pips, geometry.hold, geometry.range_stop)]
            assert len({g.reward_risk for g in same}) == len(same)
        assert len(barriers.variants(Signal("x", "clock", timeframe, {"hour": 8, "side": 1}, "test"), geometries)) == len(geometries)
    candidate = make_candidate("clock", "H4", {"hour": 8, "side": 1}, None, stop_pips=75, reward_risk="2.5", hold=20160, range_stop=5)
    assert candidate["range_stop"] == 5 and candidate["hold"] == 20160


def test_the_bisected_financing_charge_equals_the_reference_to_the_tick():
    rng = np.random.default_rng(3)
    roll_ns = np.cumsum(rng.integers(10**12, 10**14, 400)).astype(np.int64)
    roll_mult = rng.choice([1, 3], 400).astype(np.int64)
    roll_long, roll_short = rng.integers(0, 80_000, 400).astype(np.int64), rng.integers(0, 40_000, 400).astype(np.int64)
    for _ in range(500):
        entry, until = sorted(int(value) for value in rng.integers(0, int(roll_ns[-1]) + 10**13, 2))
        units, price, side = int(rng.integers(1, 300_000)), int(rng.integers(100_000_000, 160_000_000)), int(rng.choice([-1, 1]))
        args = (entry, until, units, price, side, roll_ns, roll_mult, roll_long, roll_short, 365 * 1_000_000 * 100, 3, 2)
        assert simulator_numba._accrue(*args) == kernel._accrue(*args)
    assert simulator_numba._accrue(int(roll_ns[5]), int(roll_ns[5]), 10, 10, 1, roll_ns, roll_mult, roll_long, roll_short, 1, 1, 1) == 0


def test_the_cost_split_adds_up_and_the_mid_run_is_the_gross_trade(market):
    tapes = Tapes(market)
    # A stop and a target too far to be touched in four hours: every trade is a time exit, filled at a bar open.
    candidate = make_candidate("clock", "H1", {"hour": 8, "side": 1}, None, stop_pips=360, reward_risk="5.0", hold=240)
    entries = candidate_entries(market, candidate)
    actual = run_entries(market, candidate, entries, tapes.actual, tapes.actual_config)
    mid = run_entries(market, candidate, entries, tapes.mid, tapes.mid_config)
    for (_, real, _), (_, free, _), real_tape, free_tape in zip(actual, mid, tapes.actual, tapes.mid):
        assert len(real.trades) == len(free.trades) > 20 and {trade.exit_reason for trade in real.trades} == {"time"}
        table, gross = trade_table(real_tape, real.trades, tapes.slip_ticks), trade_table(free_tape, free.trades, 0)
        assert table["identity_mismatches"] == 0
        costs = table["entry_spread"] + table["exit_spread"] + table["slippage"] + table["financing"]
        assert np.allclose(table["gross"] - costs, table["net"], atol=1e-9)
        assert np.allclose(table["slippage"], 0.2) and (table["entry_spread"] > 0.5).all() and (table["financing"] >= 0).all()
        # At the mid nothing is paid, and the move is the same move the real trade made before its costs.
        assert np.allclose(gross["gross"], gross["net"]) and not gross["financing"].any() and not gross["entry_spread"].any()
        assert np.allclose(gross["net"], table["gross"], atol=1e-3)
        expected = [float(trade.pnl) for trade in real.trades]
        assert np.allclose(table["net"] * [trade.units * 0.0001 for trade in real.trades], expected, atol=1e-6)


def test_random_entries_keep_the_hours_sides_and_number_of_the_signal(market):
    candidate = make_candidate("momentum", "H1", {"lookback": 6, "threshold_pips": 3}, None, stop_pips=30, reward_risk="2.0", hold=240)
    entries = candidate_entries(market, candidate)
    tape = market.signals["H1"]
    keys = bar_keys(tape.frame)
    first = random_entries(entries, keys, tape.fold_bounds, (7, 0))
    assert [len(order) for order, *_ in first] == [len(kept) for kept, *_ in entries] and all(len(kept) > 20 for kept, *_ in entries)
    for (kept, window, *_), (order, directions, *_), (low, high) in zip(entries, first, tape.fold_bounds):
        local = keys[low:high]
        assert len(set(order.tolist())) == len(order) and sorted(local[order].tolist()) == sorted(local[kept].tolist())
        assert sorted(directions[order].tolist()) == sorted(window[kept].tolist()) and np.count_nonzero(directions) == len(order)
        assert set(order.tolist()) != set(kept.tolist())
    again, other = random_entries(entries, keys, tape.fold_bounds, (7, 0)), random_entries(entries, keys, tape.fold_bounds, (7, 1))
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(first, again)) and any(not np.array_equal(a[0], b[0]) for a, b in zip(first, other))
    # A signal that is a time of day is its own match on the hour; matched on the year alone it is moved.
    clock = candidate_entries(market, make_candidate("clock", "H1", {"hour": 8, "side": 1}, None, stop_pips=30, reward_risk="2.0", hold=240))
    same = random_entries(clock, keys, tape.fold_bounds, (7, 0))
    moved = random_entries(clock, bar_keys(tape.frame, "year"), tape.fold_bounds, (7, 0))
    assert all(set(a[0].tolist()) == set(b[0].tolist()) for a, b in zip(clock, same)) and all(set(a[0].tolist()) != set(b[0].tolist()) for a, b in zip(clock, moved))
    with pytest.raises(ValueError):
        bar_keys(tape.frame, "regime")


def test_a_block_is_screened_and_every_look_is_counted_once(market, tmp_path):
    screen_dir, out_dir = tmp_path / "screen", tmp_path / "barriers"
    geometries = (Geometry(30, "1.0", 240), Geometry(30, "3.0", 240), Geometry(30, "2.0", 240, 10))
    block = Block("barrier_test_clock", Signal("clock_8_buy", "clock", "H1", {"hour": 8, "side": 1}, "A test signal."), geometries, match="year")
    result = run_block(market, block, screen_dir=screen_dir, out_dir=out_dir, seeds=3)
    screened = [json.loads(line) for line in (screen_dir / SCREEN_LOG).read_text(encoding="utf-8").splitlines()]
    looks = [json.loads(line) for line in (screen_dir / EXPERIMENT_LOG).read_text(encoding="utf-8").splitlines()]
    assert len(screened) == 3 and sorted(line["kind"] for line in looks) == ["baseline"] * 3 + ["cost_attribution"] * 3
    assert all(line["definition"]["matched_on"] == ["period", "year", "side", "count", "exit"] for line in looks if line["kind"] == "baseline")
    assert research_count(screen_dir) == 9 == result["N_after"]
    # The market drifts up, so a buy every morning passes; its report stays where the book looks. A report with no pass is filed away.
    assert (out_dir / "barrier_test_clock.json").exists() and result["passed"] and (screen_dir / "barrier_test_clock.json").exists()
    assert all(record["verdict"] == "passed the screen" for record in result["variants"] if record["screen"]["passed"])
    for record in result["variants"]:
        assert record["verdict"] != "implementation defect", record["verdict_detail"]
        assert record["actual"]["pooled"]["trades"] > 0 and record["random"]["seeds"] == 3 and record["random"]["net_r"] is not None
        shares = record["actual"]["pooled"]
        assert shares["target_share"] + shares["stop_share"] + shares["time_share"] + shares["other_share"] == pytest.approx(1.0)
        assert record["mid_no_cost"]["pooled"]["cost_pips"] == pytest.approx(0.0) and record["stress_1_5x"]["pooled"]["cost_pips"] > shares["cost_pips"]
    fixed = [record for record in result["variants"] if not record["range_stop"]]
    assert {record["stop_pips"] for record in fixed} == {30} and [record["target_pips"] for record in fixed] == [30.0, 90.0]
    # The same block again is the same look: nothing more is counted.
    run_block(market, block, screen_dir=screen_dir, out_dir=out_dir, seeds=3)
    assert research_count(screen_dir) == 9
    # Selling every morning in a rising market passes nothing, and that report is filed away.
    losing = Block("barrier_test_clock_sell", Signal("clock_8_sell", "clock", "H1", {"hour": 8, "side": 0}, "A test signal."), geometries[:1], match="year")
    lost = run_block(market, losing, screen_dir=screen_dir, out_dir=out_dir, seeds=2)
    assert not lost["passed"] and (screen_dir / "barriers" / "barrier_test_clock_sell.json").exists() and not (screen_dir / "barrier_test_clock_sell.json").exists()
    assert research_count(screen_dir) == 12
    lines = barriers.report_lines("test", [result, lost], 2.0, 12)
    assert sum(1 for line in lines if line.startswith("| 30p |") or line.startswith("| 1 ATR")) == 2 * 3 + 2 * 1 and any("random entries by geometry" in line for line in lines)


def test_the_pilot_is_written_down_and_fits_the_screen():
    blocks = barriers.pilot_blocks()
    assert [block.signal.family for block in blocks] == ["momentum", "mean_reversion", "breakout", "liquidity_sweep"]
    assert all(block.signal.timeframe == "H4" and 40 <= len(block.candidates()) <= 60 and block.match == "weekday_hour" for block in blocks)
    assert len({candidate["candidate_hash"] for block in blocks for candidate in block.candidates()}) == sum(len(block.candidates()) for block in blocks)


def test_batch_a_is_written_down_with_small_exits_only():
    # Spec V2.0.25: month-end displacement bands and H4 |z| fade; FVG / B / C stay out.
    blocks = barriers.batch_a_blocks()
    assert [block.signal.name for block in blocks] == [
        "h1_month_end_displace_0", "h1_month_end_displace_10", "h1_month_end_displace_15", "h1_month_end_displace_20",
        "h4_z_fade_20", "h4_z_fade_25", "h4_z_fade_30",
    ]
    assert [block.signal.params.get("displace_tenths", block.signal.params.get("z_tenths")) for block in blocks] == [0, 10, 15, 20, 20, 25, 30]
    assert all(block.geometries == barriers.BATCH_A_EXITS and len(block.candidates()) == 8 for block in blocks)
    assert sum(len(block.candidates()) for block in blocks) == 56
    assert [block.match for block in blocks] == ["year"] * 4 + ["weekday_hour"] * 3
    assert {(g.stop_pips, g.reward_risk, g.hold) for g in barriers.BATCH_A_EXITS} == {
        (20, "2.0", 240), (20, "4.0", 240), (20, "2.0", 480), (20, "4.0", 480),
        (30, "2.0", 240), (30, "4.0", 240), (30, "2.0", 480), (30, "4.0", 480),
    }
    assert len({candidate["candidate_hash"] for block in blocks for candidate in block.candidates()}) == 56


def test_a_failure_is_named_in_the_owners_terms_in_a_fixed_order():
    row = {"passed": False, "why_not": ["lost money in s2017_2020", "t 1.20 is below the luck hurdle 4.20"]}
    def runs(net, cost=0.1):
        return {"pooled": {"trades": 300, "net_r": net, "net_r_t": net * 30, "cost_r": cost}}
    assert classify(row, runs(0.05), runs(-0.02), [])[0] == "no gross trading edge"
    assert classify(row, runs(0.05), runs(0.05 / 30), [])[0] == "no gross trading edge"           # t of 1: not told from zero
    assert classify(row, runs(-0.04), runs(0.08), [])[0] == "positive gross edge destroyed by costs"
    assert classify(row, runs(0.03), runs(0.12), [])[0] == "positive net edge with insufficient statistical evidence"
    deep = {"passed": False, "why_not": ["gates: drawdown:s2011_2016", "t 1.20 is below the luck hurdle 4.20"]}
    assert classify(deep, runs(0.03), runs(0.12), [])[0] == "positive net edge with unacceptable drawdown"
    assert classify({"passed": False, "why_not": ["too few trades to judge"]}, runs(0.03), runs(0.12), [])[0] == "insufficient sample size"
    assert classify(row, runs(0.03), runs(0.12), ["M1 check left 2 exits unresolved"])[0] == "implementation defect"
    assert classify({"passed": True, "why_not": []}, runs(0.3), runs(0.4), [])[0] == "passed the screen"


def test_counting_kinds_protected_records_and_no_deliberate_wait():
    assert {"baseline", "cost_attribution"} <= set(KINDS)
    assert is_protected("research/barriers/pilot/x.json") and is_protected("research/screen/barriers/x.json") and is_protected("atlas/research_engine/barriers.py")
    assert engine_module.MIN_SECONDS_PER_TURN == 0.0
