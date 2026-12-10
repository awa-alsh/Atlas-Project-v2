"""V1.5.6: the idea screen and the persistence report.

Synthetic tapes only. Nothing here reads the data snapshot.
"""

from __future__ import annotations

import json
import math
import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from atlas.atlas_core.splits import Fold
from atlas.atlas_core.stops import price_ticks
from atlas.local_research import screen
from atlas.local_research.dsl import ALL_FAMILIES, FAMILIES, SEARCH_FAMILIES, signal_directions
from atlas.local_research.evaluate import DiscoveryContext, make_candidate
from atlas.local_research.persistence import persistence_table
from atlas.local_research.screen import IDEAS, MAX_VARIANTS, luck_hurdle, monthly_t, screen_and_record, screen_idea, screened_hashes

UTC = timezone.utc
M5 = timedelta(minutes=5)


def _dt(*parts) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def _tape(seed: int, bars: int, start: datetime, drift: int = 0) -> pd.DataFrame:
    """Random walk in 0.1 pip steps. `drift` shifts every step upward by that many steps on average."""
    rng = random.Random(seed)
    rows = []
    level = Decimal("1.13000")
    tick = Decimal("0.00001")
    for index in range(bars):
        opened = level
        moves = [opened]
        for _ in range(4):
            level += tick * (rng.randint(-12, 12) + drift)
            moves.append(level)
        spread = tick * rng.choice([11, 12, 13, 14, 20])
        rows.append({
            "open_time": start + index * M5, "close_time": start + (index + 1) * M5,
            "bid_o": float(opened), "bid_h": float(max(moves)), "bid_l": float(min(moves)), "bid_c": float(level),
            "ask_o": float(opened + spread), "ask_h": float(max(moves) + spread), "ask_l": float(min(moves) + spread), "ask_c": float(level + spread),
            "complete": True,
        })
    frame = pd.DataFrame(rows)
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame["close_time"] = pd.to_datetime(frame["close_time"], utc=True)
    return frame


def _hourly(tape: pd.DataFrame) -> pd.DataFrame:
    groups = tape.groupby(tape["open_time"].dt.floor("h"))
    return pd.DataFrame({
        "open_time": groups["open_time"].first(), "close_time": groups["close_time"].last(),
        "bid_o": groups["bid_o"].first(), "bid_h": groups["bid_h"].max(), "bid_l": groups["bid_l"].min(), "bid_c": groups["bid_c"].last(),
        "ask_o": groups["ask_o"].first(), "ask_h": groups["ask_h"].max(), "ask_l": groups["ask_l"].min(), "ask_c": groups["ask_c"].last(),
        "complete": True,
    }).reset_index(drop=True)


def _m1_of(tape: pd.DataFrame):
    opens = tape["open_time"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    minute = 60 * 10**9
    times = (opens[:, None] + minute * np.arange(5)[None, :]).reshape(-1)
    lows = np.repeat(tape["bid_o"].to_numpy(dtype=float), 5).reshape(-1, 5)
    highs = np.repeat(tape["ask_o"].to_numpy(dtype=float), 5).reshape(-1, 5)
    lows[:, 2] = tape["bid_l"].to_numpy(dtype=float)
    highs[:, 3] = tape["ask_h"].to_numpy(dtype=float)
    return times, price_ticks(lows.reshape(-1)), price_ticks(highs.reshape(-1))


@pytest.fixture(scope="module")
def rising():
    """Three separate periods of two months each, in a market that drifts up about 100 pips a day."""
    chunks = [_tape(60 + index, 85 * 288, _dt(year, 1, 10), drift=1) for index, year in enumerate((2019, 2020, 2021))]
    # Each chunk restarts near 1.13, so one chunk's rise does not leak into the next.
    tape = pd.concat(chunks, ignore_index=True)
    folds = tuple(Fold(f"s{year}", _dt(year, 1, 31, 23, 59, 59), _dt(year, 2, 1), _dt(year, 3, 28, 23, 59, 59)) for year in (2019, 2020, 2021))
    return DiscoveryContext({"M5": tape, "H1": _hourly(tape)}, tape, m1=_m1_of(tape), folds=folds)


def _clock(hour: int, side: int, **shape) -> dict:
    exit_ = {"stop_pips": 60, "reward_risk": "3.0", "hold": 240, **shape}
    return make_candidate("clock", "H1", {"hour": hour, "side": side}, None, **exit_)


def test_the_clock_signal_belongs_to_the_screen_only():
    assert "clock" in ALL_FAMILIES and "clock" not in FAMILIES
    assert all("clock" not in name for name in SEARCH_FAMILIES)  # the continuous search never proposes it
    stamps = pd.date_range("2021-03-01", periods=48, freq="h", tz="UTC")
    frame = pd.DataFrame({"close_time": stamps, "bid_c": np.linspace(1.10, 1.11, 48)})
    longs = signal_directions("clock", {"hour": 7, "side": 1}, frame)
    shorts = signal_directions("clock", {"hour": 7, "side": 0}, frame)
    at_seven = stamps.hour == 7
    assert (longs[at_seven] == 1).all() and (longs[~at_seven] == 0).all() and at_seven.sum() == 2
    assert (shorts[at_seven] == -1).all() and (shorts[~at_seven] == 0).all()
    candidate = _clock(7, 0)
    assert candidate["slice"] == "general" and candidate["calendar"] == {}


def test_every_idea_is_a_short_written_list_of_valid_variants():
    seen = set()
    for name, idea in IDEAS.items():
        variants = idea.variants()
        hashes = [variant["candidate_hash"] for variant in variants]
        assert 0 < len(variants) <= MAX_VARIANTS, name
        assert len(set(hashes)) == len(hashes), name
        assert len(idea.reason) > 40, name
        # All days of the year: no month or weekday slicing, so every month of every period counts.
        assert all(set(variant["calendar"]) <= {"session"} for variant in variants), name
        assert not seen & set(hashes), "two ideas list the same variant"
        seen |= set(hashes)
        assert variants == idea.variants()  # written down, not drawn at random
    assert set(IDEAS) == {"intraday_seasonality", "asian_range_reversion", "liquid_hours_trend"}
    assert [fold.fold_id for fold in screen.SCREEN_FOLDS] == ["s2011_2016", "s2017_2020", "s2021_2023"]
    assert screen.SCREEN_FOLDS[-1].test_end < _dt(2024, 1, 1)


def test_monthly_t_and_the_luck_hurdle():
    assert monthly_t([0.01, 0.01, 0.01]) is None and monthly_t([0.01, 0.02]) is None
    values = [0.02, 0.00, 0.01, 0.03]
    mean = sum(values) / 4
    spread = math.sqrt(sum((value - mean) ** 2 for value in values) / 3)
    assert monthly_t(values) == pytest.approx(mean / spread * 2)
    assert monthly_t([0.02, None, 0.00, 0.01, 0.03]) == pytest.approx(mean / spread * 2)
    assert luck_hurdle(1) == luck_hurdle(2) == pytest.approx(math.sqrt(2 * math.log(2)))
    assert luck_hurdle(124) == pytest.approx(math.sqrt(2 * math.log(124)))
    assert luck_hurdle(1000) > luck_hurdle(124) > luck_hurdle(24)


def test_a_variant_passes_only_if_it_holds_in_every_period_and_beats_luck(rising):
    long_side = _clock(8, 1)
    short_side = _clock(8, 0)
    thin = make_candidate("clock", "H1", {"hour": 8, "side": 1}, {"weekday": 0}, stop_pips=60, reward_risk="3.0", hold=240)  # Mondays only: eight trades
    result = screen_idea(rising, [long_side, short_side, thin])
    rows = {row["candidate_hash"]: row for row in result["variants"]}
    assert result["variants_screened_so_far"] == 3 and result["luck_hurdle_t"] == pytest.approx(luck_hurdle(3))

    # Buying every morning in a rising market: money in every period, well above the hurdle, and it survives 1.5x costs.
    winner = rows[long_side["candidate_hash"]]
    assert winner["passed"] and winner["why_not"] == [] and winner["qualified"]
    assert all(period["score"] > 0 for period in winner["periods"].values()) and len(winner["periods"]) == 3
    assert winner["t"] >= result["luck_hurdle_t"] and winner["per_trade_r"] > 0 and winner["m1_unresolved"] == 0
    assert set(winner["stress_1_5x"]) == {"s2019", "s2020", "s2021"} and all(value > 0 for value in winner["stress_1_5x"].values())
    assert result["variants"][0]["candidate_hash"] == long_side["candidate_hash"]  # best t first

    # Selling into it loses in every period and never reaches the cost stress.
    loser = rows[short_side["candidate_hash"]]
    assert not loser["passed"] and "stress_1_5x" not in loser
    assert [reason for reason in loser["why_not"] if reason.startswith("lost money in")] == ["lost money in s2019", "lost money in s2020", "lost money in s2021"]
    assert any("below the luck hurdle" in reason for reason in loser["why_not"])

    # Too few trades: no score, no pass, whatever the direction.
    rare = rows[thin["candidate_hash"]]
    assert not rare["passed"] and "too few trades to judge" in rare["why_not"]
    assert rare["t"] is None and rare["score"] is None and result["variants"][-1]["candidate_hash"] == thin["candidate_hash"]   # no t, listed last
    assert result["passed"] == [long_side["candidate_hash"]] and result["positive_in_every_period"] == 1

    # The hurdle rises with everything screened before, in any idea. A real result this strong still passes;
    # a t that only just cleared 3 variants would not clear 3,000.
    crowded = screen_idea(rising, [long_side], already_screened={f"{index:064x}" for index in range(3000)})
    assert crowded["variants_screened_so_far"] == 3001 and crowded["luck_hurdle_t"] > 4.0
    assert crowded["variants"][0]["passed"] == (crowded["variants"][0]["t"] >= crowded["luck_hurdle_t"])

    with pytest.raises(ValueError):
        screen_idea(rising, [long_side, long_side])
    with pytest.raises(ValueError):
        screen_idea(rising, [])


def test_screened_variants_are_counted_once_across_ideas(rising, tmp_path):
    first = [_clock(8, 1), _clock(8, 0)]
    body = screen_and_record(rising, "morning", "a reason", first, tmp_path)
    assert body["variants_screened_so_far"] == 2 and body["idea"] == "morning" and len(body["periods"]) == 3
    assert screened_hashes(tmp_path / "screen_log.jsonl") == {variant["candidate_hash"] for variant in first}
    stored = json.loads((tmp_path / "morning.json").read_text(encoding="utf-8"))
    assert stored["passed"] == body["passed"] and stored["luck_hurdle_t"] == pytest.approx(luck_hurdle(2))

    # Screening the same idea again adds nothing to the count.
    again = screen_and_record(rising, "morning", "a reason", first, tmp_path)
    assert again["variants_screened_so_far"] == 2
    assert len((tmp_path / "screen_log.jsonl").read_text(encoding="utf-8").splitlines()) == 2

    # A second idea is judged against everything screened so far.
    second = screen_and_record(rising, "evening", "another reason", [_clock(15, 1)], tmp_path)
    assert second["variants_screened_so_far"] == 3 and second["luck_hurdle_t"] == pytest.approx(luck_hurdle(3))


def _trials(rng, count, slice_key, lasting):
    """Untuned trials. With `lasting`, a trial's later result follows its earlier one; without, it does not."""
    earlier = rng.normal(0.0, 0.1, count)
    later = (earlier if lasting else np.zeros(count)) + rng.normal(0.0, 0.03, count)
    cost = 0.05
    return pd.DataFrame({
        "slice": slice_key, "kind": slice_key.split(":")[0], "timeframe": "M5", "stop_pips": 30, "cost": cost,
        "net_earlier": earlier - cost, "net_later": later - cost, "gross_earlier": earlier, "gross_later": later,
    })


def test_persistence_report_tells_a_lasting_edge_from_noise():
    rng = np.random.default_rng(5)
    frame = pd.concat([_trials(rng, 4000, "weekday:0", True), _trials(rng, 4000, "month:1", False)], ignore_index=True)
    table = persistence_table(frame)
    lasting, noise = table["weekday"], table["month"]
    # Where results last, the early winners stay ahead.
    assert lasting["rank_correlation"] > 0.8
    assert lasting["groups"]["top 10%"]["later_before_costs"] > 0.1 > lasting["groups"]["middle 80%"]["later_before_costs"]
    assert lasting["groups"]["top 10%"]["share_profitable_later"] > 0.9
    # Where they do not, the early winners end up level with everyone else.
    assert abs(noise["rank_correlation"]) < 0.05
    assert noise["groups"]["top 1%"]["earlier_before_costs"] > 0.2
    assert abs(noise["groups"]["top 1%"]["later_before_costs"] - noise["groups"]["middle 80%"]["later_before_costs"]) < 0.02
    assert noise["groups"]["top 10%"]["later_after_costs"] < 0
    assert table["by_stop_pips"][30]["trials"] == 8000


# ----- V1.5.7: new building blocks, the proposal reader, the loop, validation of what passes -------------

from pathlib import Path

from atlas.local_research import autoscreen, dashboard
from atlas.local_research.autoscreen import MAX_PROPOSED, backlog_ideas, idea_prompt, parse_idea, run_auto, sampled_idea, tried_summary
from atlas.local_research.dsl import FILTER_FAMILIES, SCREEN_FAMILIES
from atlas.validation.screen_watch import load_results, passed_variants, validate_passed


def _frame(rows):
    """rows: (close time, close, high, low)."""
    return pd.DataFrame({
        "close_time": pd.to_datetime([row[0] for row in rows], utc=True),
        "bid_c": [row[1] for row in rows], "bid_h": [row[2] for row in rows], "bid_l": [row[3] for row in rows],
    })


def _flat(start, periods, level=1.1000, freq="1h"):
    stamps = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    return [(stamp, level, level + 0.0005, level - 0.0005) for stamp in stamps]


def test_the_search_families_are_untouched_by_the_screen_blocks():
    assert list(FAMILIES) == ["ma_trend", "breakout", "momentum", "mean_reversion", "rsi", "vol_bands", "candle_stats", "time_of_day", "mtf", "smt", "triangle"]
    assert set(SCREEN_FAMILIES) == {
        "clock", "prev_day_break", "session_range_break", "hours", "turn_of_month", "swing_break", "liquidity_sweep", "fvg", "order_block",
        "tight_spread", "no_rollover", "nth_weekday", "turn_of_quarter", "partner_move", "prev_week_break", "weekend_gap",
        "month_end_displace", "z_fade",
    }
    assert set(FILTER_FAMILIES) == {"hours", "turn_of_month", "tight_spread", "no_rollover", "nth_weekday", "turn_of_quarter"}
    assert not any(part in SCREEN_FAMILIES for name in SEARCH_FAMILIES for part in name.split("+"))


def test_hours_filter_and_turn_of_month_filter():
    frame = _frame(_flat("2021-03-25 01:00", 24 * 12))
    stamps = frame["close_time"]
    on = signal_directions("hours", {"start": 22, "length": 4}, frame) != 0
    assert sorted(set(stamps[on].dt.hour)) == [0, 1, 22, 23] and on.sum() == 4 * 12

    # Last two weekdays of March 2021 are the 30th and 31st; the first weekday of April is the 1st.
    on = signal_directions("turn_of_month", {"last": 2, "first": 1}, frame) != 0
    days = sorted(set((stamps[on] - pd.Timedelta(microseconds=1)).dt.strftime("%m-%d")))
    assert days == ["03-30", "03-31", "04-01"]
    # February 2021 ends on a Sunday: its last weekday is Friday the 26th. Weekends are never on.
    frame = _frame(_flat("2021-02-24 01:00", 24 * 7))
    on = signal_directions("turn_of_month", {"last": 1, "first": 0}, frame) != 0
    assert sorted(set((frame["close_time"][on] - pd.Timedelta(microseconds=1)).dt.strftime("%m-%d"))) == ["02-26"]
    assert not (signal_directions("turn_of_month", {"last": 0, "first": 0}, frame) != 0).any()


def test_month_end_displace_and_z_fade():
    # Spec V2.0.25. Control matches the calendar hour; a displacement band drops a flat day and keeps a moved one.
    flat = _frame(_flat("2021-03-15 01:00", 24 * 20))
    control = signal_directions("month_end_displace", {"hour": 14, "side": 0, "last": 1, "first": 0, "displace_tenths": 0}, flat)
    blocked = signal_directions("month_end_displace", {"hour": 14, "side": 0, "last": 1, "first": 0, "displace_tenths": 10}, flat)
    assert (control < 0).sum() == 1 and not (blocked != 0).any()
    moved = flat.copy()
    day31 = (moved["close_time"] - pd.Timedelta(microseconds=1)).dt.strftime("%m-%d") == "03-31"
    moved.loc[day31, "bid_c"] = moved.loc[day31, "bid_c"] + 0.0100
    moved.loc[day31, "bid_h"] = moved.loc[day31, "bid_c"] + 0.0005
    moved.loc[day31, "bid_l"] = moved.loc[day31, "bid_c"] - 0.0005
    kept = signal_directions("month_end_displace", {"hour": 14, "side": 0, "last": 1, "first": 0, "displace_tenths": 20}, moved)
    assert (kept < 0).sum() == 1
    # z_fade tenths match mean_reversion's integer z; a tighter band fires no more often.
    rng = np.random.default_rng(4)
    stamps = pd.date_range("2021-01-01 01:00", periods=120, freq="1h", tz="UTC")
    mid = 1.18 + np.cumsum(rng.normal(0, 0.0004, len(stamps)))
    frame = pd.DataFrame({"close_time": stamps, "bid_c": mid, "bid_h": mid + 0.0003, "bid_l": mid - 0.0003})
    assert (signal_directions("z_fade", {"lookback": 20, "z_tenths": 20}, frame) == signal_directions("mean_reversion", {"lookback": 20, "z": 2}, frame)).all()
    loose = signal_directions("z_fade", {"lookback": 20, "z_tenths": 20}, frame) != 0
    tight = signal_directions("z_fade", {"lookback": 20, "z_tenths": 25}, frame) != 0
    assert tight.sum() <= loose.sum() and loose.any()


def test_a_filter_lets_a_signal_through_and_has_no_direction_of_its_own():
    rng = np.random.default_rng(3)
    stamps = pd.date_range("2021-03-01 00:05", periods=288 * 3, freq="5min", tz="UTC")
    mid = 1.18 + np.cumsum(rng.normal(0, 0.0003, len(stamps)))
    frame = pd.DataFrame({"close_time": stamps, "bid_c": mid, "bid_h": mid + 0.0002, "bid_l": mid - 0.0002})
    momentum = signal_directions("momentum", {"lookback": 12, "threshold_pips": 2}, frame)
    window = signal_directions("hours", {"start": 7, "length": 3}, frame) != 0
    both = signal_directions("hours+momentum", {"hours.start": 7, "hours.length": 3, "momentum.lookback": 12, "momentum.threshold_pips": 2}, frame)
    assert (both[window] == momentum[window]).all() and (both[~window] == 0).all() and (both != 0).any()
    two_filters = signal_directions("hours+turn_of_month", {"hours.start": 7, "hours.length": 3, "turn_of_month.last": 5, "turn_of_month.first": 5}, frame)
    assert not two_filters.any()


def test_previous_day_break_compares_with_the_trading_day_before():
    rows = _flat("2021-03-04 01:00", 24, level=1.1000)              # Thursday: 1.0995 to 1.1005
    rows += _flat("2021-03-05 01:00", 21, level=1.1020)              # Friday until 21:00: 1.1015 to 1.1025
    rows += [(pd.Timestamp(f"2021-03-07 {hour}:00", tz="UTC"), 1.1018, 1.1019, 1.1017) for hour in (23,)]   # Sunday evening: a narrow range inside Friday's
    rows += [(pd.Timestamp("2021-03-08 00:00", tz="UTC"), 1.1018, 1.1019, 1.1017)]
    rows += [(pd.Timestamp("2021-03-08 01:00", tz="UTC"), 1.1022, 1.1023, 1.1018)]   # above Sunday's range, inside Friday's
    rows += [(pd.Timestamp("2021-03-08 02:00", tz="UTC"), 1.1030, 1.1031, 1.1018)]   # above Friday's high
    rows += [(pd.Timestamp("2021-03-08 03:00", tz="UTC"), 1.1009, 1.1030, 1.1008)]   # below Friday's low
    frame = _frame(rows)
    follow = signal_directions("prev_day_break", {"buffer_pips": 0, "follow": 1}, frame)
    fade = signal_directions("prev_day_break", {"buffer_pips": 0, "follow": 0}, frame)
    stamps = frame["close_time"]
    monday = (stamps >= pd.Timestamp("2021-03-07 22:00", tz="UTC")).to_numpy()
    assert follow[monday].tolist() == [0, 0, 0, 1, -1] and fade[monday].tolist() == [0, 0, 0, -1, 1]
    # Friday sat above Thursday's high all day: every Friday bar is a break with it.
    friday = ((stamps > pd.Timestamp("2021-03-05", tz="UTC")) & (stamps < pd.Timestamp("2021-03-06", tz="UTC"))).to_numpy()
    assert (follow[friday] == 1).all()
    # A buffer the move does not clear gives nothing; the first day has nothing to compare with.
    assert not signal_directions("prev_day_break", {"buffer_pips": 20, "follow": 1}, frame)[monday].any()
    assert not follow[: 23].any()


def test_session_range_break_acts_only_after_its_window_has_closed():
    rows = []
    for hour in range(1, 7):                                           # bars closing 01:00 to 06:00 make the 00:00-06:00 range
        rows.append((pd.Timestamp(f"2021-03-09 {hour:02d}:00", tz="UTC"), 1.1000 + hour * 0.0001, 1.1010, 1.0990))
    rows.append((pd.Timestamp("2021-03-09 07:00", tz="UTC"), 1.1005, 1.1009, 1.1001))   # inside the range
    rows.append((pd.Timestamp("2021-03-09 08:00", tz="UTC"), 1.1016, 1.1017, 1.1004))   # above it
    rows.append((pd.Timestamp("2021-03-09 09:00", tz="UTC"), 1.0985, 1.1016, 1.0984))   # below it
    rows.append((pd.Timestamp("2021-03-10 01:00", tz="UTC"), 1.1100, 1.1101, 1.1099))   # next day, inside its own window: no signal
    frame = _frame(rows)
    params = {"start_hour": 0, "length": 6, "buffer_pips": 0, "follow": 1}
    assert signal_directions("session_range_break", params, frame).tolist() == [0, 0, 0, 0, 0, 0, 0, 1, -1, 0]
    assert signal_directions("session_range_break", {**params, "follow": 0}, frame).tolist() == [0, 0, 0, 0, 0, 0, 0, -1, 1, 0]
    assert signal_directions("session_range_break", {**params, "buffer_pips": 10}, frame).tolist() == [0] * 10
    # A window that would run past midnight is not a window of one day.
    assert not signal_directions("session_range_break", {"start_hour": 20, "length": 6, "buffer_pips": 0, "follow": 1}, frame).any()


def _reply(**changes):
    body = {
        "name": "Pound Divergence London",
        "reason": "A divergence between the euro and the pound in London hours may resolve.",
        "variants": [
            {"family": "hours+smt", "timeframe": "M30", "params": {"hours.start": 7, "hours.length": 9, "smt.lookback": 10}, "calendar": {}, "direction": "both", "stop_pips": 30, "reward_risk": "2.0", "hold": 240},
        ],
    }
    body.update(changes)
    return json.dumps(body)


def test_a_model_reply_is_read_as_a_form_and_nothing_else():
    idea = parse_idea(_reply())
    assert idea["name"] == "pound_divergence_london" and len(idea["candidates"]) == 1
    assert idea["candidates"][0]["family"] == "hours+smt" and idea["candidates"][0]["slice"] == "general"

    # Harmless slips are tidied: the wrong order of a pair, numbers off the grid or out of bounds, a calendar written loosely.
    loose = {"family": "momentum+hours", "timeframe": "H1", "params": {"hours.start": 8, "hours.length": 6, "momentum.lookback": 300, "momentum.threshold_pips": 4.6}, "calendar": {"session": ["london"]}, "direction": "long", "stop_pips": 33, "reward_risk": 2, "hold": 250}
    unknown = {"family": "hours+london_magic", "timeframe": "H1", "params": {}, "calendar": {}, "direction": "both", "stop_pips": 30, "reward_risk": "2.0", "hold": 240}
    filter_alone = {"family": "hours", "timeframe": "H1", "params": {"start": 8, "length": 6}, "calendar": {}, "direction": "both", "stop_pips": 30, "reward_risk": "2.0", "hold": 240}
    month_slice = {"family": "clock", "timeframe": "H1", "params": {"hour": 8, "side": 1}, "calendar": {"month": 3}, "direction": "both", "stop_pips": 30, "reward_risk": "2.0", "hold": 240}
    missing = {"family": "momentum", "timeframe": "H1", "params": {"lookback": 12}, "calendar": "none", "direction": "both", "stop_pips": 30, "reward_risk": "2.0", "hold": 240}
    bad_timeframe = {"family": "clock", "timeframe": "M1", "params": {"hour": 8, "side": 1}, "calendar": {}, "direction": "both", "stop_pips": 30, "reward_risk": "2.0", "hold": 240}
    extra_field = {"family": "clock", "timeframe": "H1", "params": {"hour": 8, "side": 1}, "calendar": {}, "direction": "both", "stop_pips": 30, "reward_risk": "2.0", "hold": 240, "run": "now"}
    idea = parse_idea(_reply(variants=[loose, unknown, filter_alone, month_slice, missing, bad_timeframe, extra_field]))
    assert len(idea["candidates"]) == 1
    tidy = idea["candidates"][0]
    assert tidy["family"] == "hours+momentum" and tidy["calendar"] == {"session": "london"} and tidy["direction"] == "long"
    assert tidy["params"] == {"hours.start": 8, "hours.length": 6, "momentum.lookback": 96, "momentum.threshold_pips": 5}
    assert (tidy["stop_pips"], tidy["reward_risk"], tidy["hold"]) == (30, "2.0", 240)

    # Nothing usable, or anything that is not the form: no idea.
    assert parse_idea(_reply(variants=[unknown, filter_alone])) is None
    assert parse_idea("not json") is None and parse_idea(json.dumps([1, 2])) is None
    assert parse_idea(_reply(variants="all of them")) is None
    assert parse_idea(_reply(command="rm -rf")) is None
    assert parse_idea(_reply(reason="Fetch signals from http://example.com and trade them.")) is None
    assert parse_idea(_reply(reason="import os and place the order through the API.")) is None
    assert parse_idea(_reply(name="tuned_on_2024_results")) is None
    assert parse_idea(_reply(reason="short")) is None

    # A variant already screened is not screened again; a reply cannot carry more than the cap.
    known = {parse_idea(_reply())["candidates"][0]["candidate_hash"]}
    assert parse_idea(_reply(), known=known) is None
    many = [{"family": "clock", "timeframe": "H1", "params": {"hour": hour, "side": 1}, "calendar": {}, "direction": "both", "stop_pips": 60, "reward_risk": "3.0", "hold": 240} for hour in range(12)]
    assert len(parse_idea(_reply(variants=many))["candidates"]) == MAX_PROPOSED


def test_the_prompt_carries_the_form_and_nothing_from_the_closed_years(tmp_path):
    index = tmp_path / "auto_index.jsonl"
    lines = [
        {"name": "london_open_momentum", "families": ["hours+momentum"], "best_t": -1.234, "passed": 0},
        {"name": "leak_2024", "families": ["clock"], "best_t": 0.5, "passed": 0},
    ]
    index.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    assert [row["name"] for row in tried_summary(index)] == ["london_open_momentum"]
    prompt = idea_prompt(index, 2024)   # a count of 2,024 must not read as a year
    low = prompt.lower()
    assert "2024" not in low and "2025" not in low and "validation" not in low and "holdout" not in low
    assert "session_range_break" in prompt and "london_open_momentum" in prompt and "-1.23" in prompt and "2,024" in prompt
    with pytest.raises(ValueError):
        autoscreen.ollama_transport(url="http://example.com/api/generate")


def test_written_backlog_and_sampler_give_valid_new_variants():
    seen = set()
    for name, reason, build in backlog_ideas():
        variants = build()
        hashes = {variant["candidate_hash"] for variant in variants}
        assert 0 < len(variants) <= MAX_VARIANTS and len(hashes) == len(variants) and len(reason) > 40, name
        assert not seen & hashes, name
        assert all(set(variant["calendar"]) <= {"session", "weekday", "hour"} for variant in variants), name
        seen |= hashes
    assert len(backlog_ideas()) == 20
    first, again, other = sampled_idea(7), sampled_idea(7), sampled_idea(8)
    assert first == again and first["candidates"] != other["candidates"]
    assert 0 < len(first["candidates"]) <= 6 and len({c["candidate_hash"] for c in first["candidates"]}) == len(first["candidates"])
    taken = {c["candidate_hash"] for c in first["candidates"]}
    fresh = sampled_idea(7, known=taken)
    assert fresh is None or not taken & {c["candidate_hash"] for c in fresh["candidates"]}


def _clock_idea(name, hour, side):
    return {"name": name, "reason": "A fixed side at a fixed hour, for the test.", "candidates": [_clock(hour, side)]}


def test_the_loop_runs_backlog_then_model_then_sampler_and_never_stalls(rising, tmp_path, monkeypatch):
    monkeypatch.setattr(autoscreen, "backlog_ideas", lambda: [("morning", "Buy every morning in the test market, to see the loop run.", lambda: [_clock(8, 1), _clock(8, 0)])])
    monkeypatch.setattr(autoscreen, "sampled_idea", lambda seq, seed=17, known=frozenset(), instrument="EUR_USD": _clock_idea(f"sample_{seq}", 10 + seq, 1))
    replies = iter([
        json.dumps({"name": "evening", "reason": "Buy every evening in the test market.", "variants": [{"family": "clock", "timeframe": "H1", "params": {"hour": 15, "side": 1}, "calendar": {}, "direction": "both", "stop_pips": 60, "reward_risk": "3.0", "hold": 240}]}),
        "this is not json",
        json.dumps({"name": "broken", "reason": "No usable variant in this reply.", "variants": [{"family": "nothing"}]}),
    ])
    prompts = []

    def transport(prompt, seed):
        prompts.append(prompt)
        return next(replies)

    said = []
    summary = run_auto(None, out_dir=tmp_path, max_ideas=3, transport=transport, context=rising, say=said.append)
    assert summary["stopped"] == "max_ideas" and summary["by_origin"] == {"backlog": 1, "model": 1, "sampler": 1, "refine": 0, "crosspair": 0}
    lines = [json.loads(line) for line in (tmp_path / "auto_index.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(line["seq"], line["origin"], line["name"]) for line in lines] == [(0, "backlog", "morning"), (1, "model", "evening"), (2, "sampler", "sample_2")]
    assert [line["variants_screened_so_far"] for line in lines] == [2, 3, 4] and summary["variants_screened_so_far"] == 4
    assert lines[0]["passed"] == 1 and len(lines[0]["passed_hashes"]) == 1          # buying in the rising test market
    assert all((tmp_path / line["report"]).exists() for line in lines)
    assert len(prompts) == 3 and "morning" in prompts[0]                            # the model is told what was tried
    assert not list(tmp_path.glob("0000*.json"))                                    # reports live under auto/

    # A second start continues the numbering and does not repeat the backlog. Turn 3 is the program's:
    # it steps around the best variant so far, here the morning buy.
    summary = run_auto(None, out_dir=tmp_path, max_ideas=1, transport=None, context=rising, say=said.append)
    assert summary["by_origin"] == {"backlog": 0, "model": 0, "sampler": 0, "refine": 1, "crosspair": 0}
    refined = json.loads((tmp_path / "auto_index.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert refined["seq"] == 3 and refined["origin"] == "refine" and refined["name"].startswith("refine_") and refined["families"] == ["clock"]
    assert 0 < refined["variants"] <= MAX_PROPOSED and refined["focus"] is None

    # The model being down does not stop the loop.
    def down(prompt, seed):
        raise ConnectionError("no model")

    summary = run_auto(None, out_dir=tmp_path, max_ideas=1, transport=down, context=rising, say=said.append)
    assert summary["by_origin"]["sampler"] == 1 and any("model unavailable" in line for line in said)

    # The stop file ends it before anything is run. No sampler and no model: nothing left.
    (tmp_path / "STOP").write_text("", encoding="utf-8")
    assert run_auto(None, out_dir=tmp_path, max_ideas=5, transport=None, context=rising, say=said.append)["stopped"] == "stop_file"
    (tmp_path / "STOP").unlink()
    assert run_auto(None, out_dir=tmp_path, transport=None, context=rising, use_sampler=False, say=said.append)["stopped"] == "nothing_left"


class _FakeScorer:
    def __init__(self):
        self.seen = []

    def score(self, row):
        self.seen.append(row["candidate_hash"])
        return {"candidate_hash": row["candidate_hash"], "timeframe": row["timeframe"], "family": row["family"], "status": "PASSED", "validation_score": 0.0012, "months": 35, "positive_months": 20, "closed_trades": 300, "max_drawdown": 0.03}

    def validated(self):
        return len(self.seen)


def test_what_passes_the_screen_is_validated_once_by_a_separate_step(rising, tmp_path, monkeypatch):
    built = []

    def make_scorer(timeframes, instrument="EUR_USD"):
        assert instrument == "EUR_USD"
        built.append(tuple(timeframes))
        return make_scorer.scorer

    make_scorer.scorer = _FakeScorer()
    # Nothing has passed: the scorer is never built, so nothing from the closed years is read.
    assert validate_passed(tmp_path, make_scorer, lambda line: None) == 0 and built == []

    monkeypatch.setattr(autoscreen, "backlog_ideas", lambda: [("morning", "Buy every morning in the test market, to see the loop run.", lambda: [_clock(8, 1), _clock(8, 0)])])
    run_auto(None, out_dir=tmp_path, max_ideas=1, transport=None, context=rising, use_sampler=False, say=lambda line: None)
    screen_and_record(rising, "by_hand", "An idea screened by hand.", [_clock(9, 1), _clock(9, 0)], tmp_path)
    passed = passed_variants(tmp_path)
    assert sorted(row["idea"] for row in passed) == ["00000_morning", "by_hand"] and all(row["passed"] for row in passed)

    said = []
    assert validate_passed(tmp_path, make_scorer, said.append) == 2 and built == [("H1",)]
    results = load_results(tmp_path)
    assert set(results) == {row["candidate_hash"] for row in passed}
    one = next(iter(results.values()))
    assert one["status"] == "PASSED" and one["screen_t"] > 0 and set(one["screen_periods"]) == {"s2019", "s2020", "s2021"} and "60p stop" in one["exit"]
    # Again: nothing new, nothing validated twice.
    assert validate_passed(tmp_path, make_scorer, said.append) == 0 and built == [("H1",)] and len(make_scorer.scorer.seen) == 2

    # The page shows what passed and its check on the years never used to pick.
    screen_state = dashboard.load_screen(tmp_path)
    assert screen_state["exists"] and screen_state["screened"] == 4 and screen_state["ideas"] == 1 and len(screen_state["validated"]) == 2
    block = dashboard._screen_block(screen_state)
    assert "Variants that passed: 2" in block and "passed" in block and "written list" in block and "morning" in block
    assert "has not run yet" in dashboard._screen_block(dashboard.load_screen(tmp_path / "nowhere"))
    assert dashboard.screen_dir_for(Path("research/discovery/discovery_v15.sqlite")) == Path("research/screen")


# ----- loop health fixes of 06:25 UTC: steering the model, and the cost tapes -----------------------------


def test_the_model_is_steered_across_every_building_block(tmp_path):
    from atlas.local_research.autoscreen import FOCI, REFINE_EVERY, focus_for

    listed = " ".join(FOCI)
    for name in autoscreen.BLOCKS:
        assert f"'{name}'" in listed, name                       # every block and every filter gets a turn
    assert "one weekday" in listed and "one UTC hour" in listed and "H4 or the D" in listed
    # Refinement turns belong to the program; the model's turns walk the list in order with nothing skipped.
    model_turns = [focus_for(seq) for seq in range(4 * len(FOCI)) if seq % REFINE_EVERY != REFINE_EVERY - 1]
    assert model_turns[: len(FOCI)] == list(FOCI) and model_turns[len(FOCI) : 2 * len(FOCI)] == list(FOCI)
    index = tmp_path / "auto_index.jsonl"
    assert FOCI[0] in idea_prompt(index, 10, seq=0) and FOCI[1] in idea_prompt(index, 10, seq=1) and FOCI[3] in idea_prompt(index, 10, seq=4)


def _report(folder, label, t, family, params, **shape):
    variant = {"family": family, "timeframe": "H1", "params": params, "calendar": {}, "direction": "both", "stop_pips": 60, "reward_risk": "3.0", "hold": 240, "t": t, "score": t / 10000, **shape}
    (folder / "auto").mkdir(exist_ok=True)
    (folder / "auto" / f"{label}.json").write_text(json.dumps({"variants": [variant, {**variant, "t": t - 1}]}), encoding="utf-8")
    return {"seq": int(label[:5]), "name": label[6:], "best_t": t, "families": [family], "passed": 0, "report": f"auto/{label}.json"}


def test_the_closest_ideas_are_refined_by_the_program_one_step_at_a_time(tmp_path):
    from atlas.local_research.autoscreen import closest_so_far, one_step_neighbours, refined_idea

    index = tmp_path / "auto_index.jsonl"
    assert closest_so_far(tmp_path) == [] and refined_idea(3, tmp_path) is None     # nothing run yet: nothing to refine
    month_end = {"clock.hour": 15, "clock.side": 0, "turn_of_month.last": 1, "turn_of_month.first": 0}
    lines = [
        _report(tmp_path, "00000_month_end", 2.15, "clock+turn_of_month", month_end),
        _report(tmp_path, "00001_london_ma", -6.7, "hours+ma_trend", {"hours.start": 7, "hours.length": 3, "ma_trend.fast": 12, "ma_trend.slow": 48}),
        _report(tmp_path, "00002_weekday", 1.28, "clock", {"hour": 8, "side": 0}, calendar={"weekday": 2}),
        {"seq": 3, "name": "lost_report", "best_t": 9.9, "families": ["clock"], "passed": 0, "report": "auto/00003_missing.json"},
        {"seq": 4, "name": "no_t", "best_t": None, "families": ["clock"], "passed": 0, "report": "auto/00000_month_end.json"},
        _report(tmp_path, "00005_refine_month_end", 2.60, "clock+turn_of_month", {**month_end, "clock.hour": 16}),
    ]
    index.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    closest = closest_so_far(tmp_path)
    # An idea and its refinements are one idea; the variant shown is the best any of them reached.
    assert [(row["name"], row["t"]) for row in closest] == [("month_end", 2.6), ("weekday", 1.28), ("london_ma", -6.7)]
    assert closest[0]["variant"]["params"]["clock.hour"] == 16 and "t" not in closest[0]["variant"]
    assert [row["name"] for row in closest_so_far(tmp_path, count=1)] == ["month_end"]
    prompt = idea_prompt(index, 482, seq=4)
    assert "month_end" in prompt and "turn_of_month.last" in prompt
    low = prompt.lower()
    assert "2024" not in low and "validation" not in low and "holdout" not in low

    base = closest[0]["variant"]
    steps = one_step_neighbours(base)
    own = make_candidate(base["family"], base["timeframe"], base["params"], None, stop_pips=60, reward_risk="3.0", hold=240)
    hashes = [step["candidate_hash"] for step in steps]
    assert len(set(hashes)) == len(hashes) and own["candidate_hash"] not in hashes
    changed = []
    for step in steps:
        differs = [name for name in step["params"] if step["params"][name] != base["params"][name]]
        differs += [key for key in ("stop_pips", "reward_risk", "hold", "direction") if str(step[key]) != str(base[key])]
        assert len(differs) == 1, differs                                   # exactly one thing moved
        changed.append(differs[0])
    # A range stop in place of the fixed one is one more step; the fixed stop is then recorded as 30.
    assert sorted(step["range_stop"] for step in steps if step["range_stop"]) == [10] and [step["stop_pips"] for step in steps if step["range_stop"]] == [30]
    assert set(changed) == {"clock.hour", "turn_of_month.last", "turn_of_month.first", "stop_pips", "reward_risk", "hold"}
    assert sorted(step["params"]["clock.hour"] for step in steps if step["params"]["clock.hour"] != 16) == [14, 15, 17, 18]
    assert all(step["params"]["clock.side"] == 0 and step["direction"] == "both" for step in steps)   # never the opposite trade, never a dropped side on a clock
    # A signal that trades both sides also gets its long-only and short-only forms; a calendar hour moves by one.
    two_sided = {"family": "momentum", "timeframe": "H1", "params": {"lookback": 12, "threshold_pips": 5}, "calendar": {"hour": 0}, "direction": "both", "stop_pips": 5, "reward_risk": "1.0", "hold": 60}
    steps = one_step_neighbours(two_sided)
    assert {step["direction"] for step in steps} == {"both", "long", "short"}
    assert sorted(step["calendar"]["hour"] for step in steps if step["calendar"]["hour"] != 0) == [1, 23]
    assert {step["stop_pips"] for step in steps if not step["range_stop"]} == {5, 8} and all(step["hold"] >= 60 for step in steps)   # the grid ends are respected

    # Turns on t (every other refinement turn: 3, 11, 19 ...). The closest ideas take turns, and a refinement
    # never repeats a screened variant. An idea that lost money (london_ma, t -6.7) is never refined.
    first, second, third = refined_idea(3, tmp_path), refined_idea(11, tmp_path), refined_idea(19, tmp_path)
    assert (first["name"], second["name"], third["name"]) == ("refine_month_end", "refine_weekday", "refine_month_end")
    assert 0 < len(first["candidates"]) <= MAX_PROPOSED and first == refined_idea(3, tmp_path) and "t +2.60" in first["reason"]
    # An idea that has stopped improving runs out of neighbours and is dropped; the others carry on.
    taken = {candidate["candidate_hash"] for candidate in one_step_neighbours(base)}
    assert {refined_idea(seq, tmp_path, known=taken)["name"] for seq in (3, 11, 19)} == {"refine_weekday"}
    everything = taken | {c["candidate_hash"] for c in one_step_neighbours(closest[1]["variant"])}
    assert refined_idea(3, tmp_path, known=everything) is None
    # When an idea drops out, the next one down the list with a positive t takes its place.
    lines.append(_report(tmp_path, "00006_evening_fade", 0.9, "session_range_break", {"start_hour": 19, "length": 3, "buffer_pips": 13, "follow": 0}))
    index.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    assert {refined_idea(seq, tmp_path, known=everything)["name"] for seq in (3, 11)} == {"refine_evening_fade"}

    # The turns in between (7, 15 ...) climb R per month instead: the profit per month in units of risk.
    # These helper reports carry no trade counts, so nothing has an R per month and there is nothing to refine on it.
    assert refined_idea(7, tmp_path) is None and closest_so_far(tmp_path, by="r") == []
    paying = _report(tmp_path, "00007_often", 0.4, "momentum", {"lookback": 12, "threshold_pips": 5})
    report = tmp_path / "auto" / "00007_often.json"
    rows = json.loads(report.read_text(encoding="utf-8"))["variants"]
    rows[0].update({"per_trade_r": 0.02, "closed_trades": 3120, "months": 156})       # 20 trades a month at +0.02R: +0.40R a month
    rows[1].update({"per_trade_r": 0.10, "closed_trades": 156, "months": 156})        # 1 trade a month at +0.10R: +0.10R a month
    report.write_text(json.dumps({"variants": rows}), encoding="utf-8")
    lines.append({**paying, "best_r": 0.40})
    index.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    by_r = closest_so_far(tmp_path, by="r")
    assert [(row["name"], row["r_per_month"], row["trades_per_month"]) for row in by_r] == [("often", 0.4, 20.0)]
    climb = refined_idea(7, tmp_path)
    assert climb["name"] == "refine_often" and "+0.40R a month" in climb["reason"]
    assert [row["name"] for row in closest_so_far(tmp_path)][0] == "month_end"            # ranking on t is unchanged by it


def test_one_turn_in_eight_is_a_random_sample_whatever_the_model_says(rising, tmp_path, monkeypatch):
    from atlas.local_research.autoscreen import EXPLORE_EVERY, EXPLORE_TURN, REFINE_EVERY

    assert EXPLORE_TURN % REFINE_EVERY != REFINE_EVERY - 1                  # never on a refinement turn
    monkeypatch.setattr(autoscreen, "backlog_ideas", lambda: [])
    monkeypatch.setattr(autoscreen, "sampled_idea", lambda seq, seed=17, known=frozenset(), instrument="EUR_USD": _clock_idea(f"sample_{seq}", seq % 24, 1))
    monkeypatch.setattr(autoscreen, "refined_idea", lambda seq, out_dir, known=frozenset(), seed=17, instrument="EUR_USD": _clock_idea(f"refine_{seq}", seq % 24, 0))

    def model(prompt, seed):
        hour = len(model.calls)
        model.calls.append(seed)
        return json.dumps({"name": f"model_{hour}", "reason": "A fixed side at a fixed hour, from the model.", "variants": [{"family": "clock", "timeframe": "H1", "params": {"hour": hour, "side": 1}, "calendar": {}, "direction": "both", "stop_pips": 120, "reward_risk": "1.0", "hold": 240}]})

    model.calls = []
    run_auto(None, out_dir=tmp_path, max_ideas=2 * EXPLORE_EVERY, transport=model, context=rising, say=lambda line: None)
    lines = [json.loads(line) for line in (tmp_path / "auto_index.jsonl").read_text(encoding="utf-8").splitlines()]
    origins = [line["origin"] for line in lines]
    assert origins == ["model", "model", "model", "refine", "model", "sampler", "model", "refine"] * 2
    assert [line["seq"] for line in lines if line["origin"] == "sampler"] == [5, 13]


def test_the_cost_stress_tapes_equal_the_official_widening(rising):
    from dataclasses import replace as _replace

    from atlas.execution import prepare_tape, widen_quotes
    from atlas.local_research.screen import STRESS_FACTOR, stressed_context, widen_tape

    frame = _tape(9, 600, _dt(2021, 3, 1))
    base = prepare_tape(frame)
    quick = widen_tape(base, STRESS_FACTOR)
    official = prepare_tape(widen_quotes(frame, STRESS_FACTOR))
    for name in ("open_ns", "close_ns", "bid_o", "bid_h", "bid_l", "bid_c", "ask_o", "ask_h", "ask_l", "ask_c"):
        assert np.array_equal(getattr(quick, name), getattr(official, name)), name
    assert np.array_equal(quick.ask_o - quick.bid_o, (base.ask_o - base.bid_o) * 3 // 2)   # the spread is 1.5 times as wide

    # A spread that does not split into whole ticks is not approximated.
    odd = frame.copy()
    odd["ask_o"] = odd["bid_o"] + 0.00000001
    assert widen_tape(prepare_tape(odd), STRESS_FACTOR) is None

    # Through the simulator: the same trades and the same returns as the frame transform.
    slow = rising.variant(config=_replace(rising.config, cost_multiplier=STRESS_FACTOR), transform=lambda part: widen_quotes(part, STRESS_FACTOR))
    fast = stressed_context(rising)
    assert fast.m1 is None and fast.config.cost_multiplier == STRESS_FACTOR and fast.execution_tapes is not rising.execution_tapes
    for candidate in (_clock(8, 1), _clock(15, 0, stop_pips=20, reward_risk="1.0", hold=60)):
        a, b = slow.evaluate(candidate), fast.evaluate(candidate)
        assert a["closed_trades"] == b["closed_trades"] > 0
        assert [fold["geometric_monthly"] for fold in a["folds"]] == [fold["geometric_monthly"] for fold in b["folds"]]
        assert [fold["final_equity"] for fold in a["folds"]] == [fold["final_equity"] for fold in b["folds"]]
        plain = rising.evaluate(candidate)
        assert [fold["final_equity"] for fold in plain["folds"]] != [fold["final_equity"] for fold in b["folds"]]   # the stress does change the result


def test_the_page_shows_the_idea_screen_alone_and_keeps_the_earlier_search_on_its_own_page(tmp_path):
    screen_dir = tmp_path / "screen"
    (screen_dir).mkdir()
    lines = [
        {"seq": 0, "origin": "backlog", "name": "month_end_flow", "reason": "Month-end flows.", "families": ["clock+turn_of_month"], "variants": 30, "best_t": 2.15, "positive_in_every_period": 1, "passed": 0, "luck_hurdle_t": 3.25},
        {"seq": 1, "origin": "model", "name": "london_ma", "reason": "London trend.", "families": ["hours+ma_trend"], "variants": 4, "best_t": -6.7, "positive_in_every_period": 0, "passed": 0, "luck_hurdle_t": 3.3},
        {"seq": 2, "origin": "refine", "name": "refine_month_end_flow", "reason": "One-step changes.", "families": ["clock+turn_of_month"], "variants": 8, "best_t": 3.05, "positive_in_every_period": 3, "passed": 0, "luck_hurdle_t": 3.6},
    ]
    (screen_dir / "auto_index.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    (screen_dir / "screen_log.jsonl").write_text("".join(json.dumps({"candidate_hash": f"{index:064x}"}) + "\n" for index in range(42)), encoding="utf-8")
    (screen_dir / "auto").mkdir()
    best = {"timeframe": "H1", "family": "clock+turn_of_month", "params": {"clock.hour": 16}, "calendar": {}, "stop_pips": 90, "reward_risk": "3.0", "hold": 120, "score": 0.00022, "t": 3.05, "max_drawdown": 0.0123, "closed_trades": 156, "per_trade_r": 0.061,
            "periods": {"s2011_2016": {"score": 0.00019}, "s2017_2020": {"score": 0.00005}, "s2021_2023": {"score": 0.00042}}}
    unscored = {**best, "score": None, "t": 9.9, "periods": {"s2011_2016": {"score": 0.5}}}      # too few trades: never an idea's best version
    (screen_dir / "auto" / "00002_refine_month_end_flow.json").write_text(json.dumps({"variants": [unscored, best]}), encoding="utf-8")
    (screen_dir / "auto" / "00001_london_ma.json").write_text(json.dumps({"variants": [{**best, "family": "hours+ma_trend", "score": -0.004, "t": -6.7}]}), encoding="utf-8")
    lines[2]["report"] = "auto/00002_refine_month_end_flow.json"
    lines[1]["report"] = "auto/00001_london_ma.json"
    (screen_dir / "auto_index.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    ledger = tmp_path / "discovery" / "discovery_v15.sqlite"
    state = dashboard.load_state(ledger)
    # The money figures of the best version: per month, per year, per period, worst fall, trades.
    page = dashboard.render(state, earlier=False)
    assert "+0.022%" in page and "+0.26%" in page and "+0.019% / +0.005% / +0.042%" in page and "1.2%" in page and "+0.061R" in page
    assert "stop 90 pips, target 3.0x, hold 120 min" in page and "0.25% of the account risked on each trade" in page
    # An idea and its refinement are one row, shown with the best t either reached.
    assert [(row["root"], row["best_t"]) for row in state["screen"]["closest"]] == [("month_end_flow", 3.05), ("london_ma", -6.7)]
    alone = dashboard.render(state, earlier=False)
    assert "Atlas idea screen" in alone and "Closest so far" in alone and "month_end_flow" in alone and "+3.05" in alone
    assert "Every idea trades all year" in alone and "program refining the closest ideas" in alone
    assert "Best so far by month" not in alone and "Qualified candidates" not in alone and 'href="/earlier"' in alone
    full = dashboard.render(state)
    assert "Best so far by month" in full and "Earlier search" in full and "Closest so far" in full
