"""V1.5.13 to V1.5.15: cost and information blocks, stops sized to the range, the loop on two pairs, the scoreboard.

Synthetic tapes only. Nothing here reads the data snapshot.
"""

from __future__ import annotations

import json
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from test_v15_book import _clock, _dt, _hourly, _m1_of, _tape

from atlas.atlas_core.rewards import RANGE_STOPS
from atlas.atlas_core.splits import Fold
from atlas.local_research import autoscreen, dashboard
from atlas.local_research.autoscreen import LOOP_TIMEFRAMES, PAIR_BLOCK, parse_idea, run_auto
from atlas.local_research.book import block_scoreboard
from atlas.local_research.dsl import SpecError, signal_directions
from atlas.local_research.evaluate import DiscoveryContext, make_candidate


def _hours(start: str, end: str) -> pd.DatetimeIndex:
    """Hourly bar closes with the weekend taken out, as a market has it."""
    stamps = pd.date_range(start, end, freq="h", tz="UTC")
    inside = stamps - pd.Timedelta(microseconds=1)
    closed = (inside.day_of_week == 5) | ((inside.day_of_week == 4) & (inside.hour >= 22)) | ((inside.day_of_week == 6) & (inside.hour < 22))
    return stamps[~closed]


def _days_on(stamps, signal) -> list:
    return sorted(set((stamps[signal != 0] - pd.Timedelta(microseconds=1)).strftime("%m-%d")))


def test_spread_and_rollover_filters():
    frame = pd.DataFrame({"close_time": pd.date_range("2021-03-01 01:00", periods=4, freq="h", tz="UTC"), "bid_c": [1.2000] * 4, "ask_c": [1.20008, 1.20012, 1.20013, 1.20020]})
    assert signal_directions("tight_spread", {"max_tenths": 12}, frame).tolist() == [1, 1, 0, 0]
    assert signal_directions("tight_spread", {"max_tenths": 30}, frame).tolist() == [1, 1, 1, 1]
    day = pd.DataFrame({"close_time": pd.date_range("2021-03-02 00:00", periods=24, freq="h", tz="UTC"), "bid_c": [1.2] * 24})
    hours = day["close_time"].dt.hour
    assert sorted(hours[signal_directions("no_rollover", {"margin": 0}, day) == 0]) == [21, 22]
    assert sorted(hours[signal_directions("no_rollover", {"margin": 2}, day) == 0]) == [0, 19, 20, 21, 22, 23]


def test_calendar_filters_use_the_calendar_alone():
    stamps = _hours("2021-02-24 01:00", "2021-04-07 00:00")
    frame = pd.DataFrame({"close_time": stamps, "bid_c": 1.2})
    # The first Friday of March 2021 is the 5th and of April the 2nd; the fifth Wednesday of March is the 31st.
    assert _days_on(stamps, signal_directions("nth_weekday", {"weekday": 4, "nth": 1}, frame)) == ["03-05", "04-02"]
    assert _days_on(stamps, signal_directions("nth_weekday", {"weekday": 2, "nth": 5}, frame)) == ["03-31"]
    # Quarter end: the last two weekdays of March and the first of April. The end of February is not a quarter end.
    assert _days_on(stamps, signal_directions("turn_of_quarter", {"last": 2, "first": 1}, frame)) == ["03-30", "03-31", "04-01"]
    assert _days_on(stamps, signal_directions("turn_of_quarter", {"last": 0, "first": 0}, frame)) == []
    assert _days_on(stamps, signal_directions("turn_of_month", {"last": 1, "first": 0}, frame)) == ["02-26", "03-31"]


def test_the_other_dollar_pair_as_a_signal():
    frame = pd.DataFrame({"close_time": pd.date_range("2021-03-01 01:00", periods=5, freq="h", tz="UTC"), "bid_c": [1.2] * 5, "gu_mid": [1.3000, 1.3000, 1.3012, 1.3012, 1.2990]})
    assert signal_directions("partner_move", {"lookback": 1, "threshold_pips": 10, "follow": 1}, frame).tolist() == [0, 0, 1, 0, -1]
    assert signal_directions("partner_move", {"lookback": 1, "threshold_pips": 10, "follow": 0}, frame).tolist() == [0, 0, -1, 0, 1]
    assert signal_directions("partner_move", {"lookback": 2, "threshold_pips": 10, "follow": 1}, frame).tolist() == [0, 0, 1, 1, -1]
    assert not signal_directions("partner_move", {"lookback": 1, "threshold_pips": 30, "follow": 1}, frame).any()
    assert not signal_directions("partner_move", {"lookback": 1, "threshold_pips": 10, "follow": 1}, frame.drop(columns="gu_mid")).any()


def test_previous_week_levels_and_the_weekend_gap():
    stamps = _hours("2021-03-01 01:00", "2021-03-09 00:00")           # one full week, then Sunday evening and Monday
    close = np.full(len(stamps), 1.1020)
    frame = pd.DataFrame({"close_time": stamps, "bid_o": close.copy(), "bid_h": close + 0.0030, "bid_l": close - 0.0020, "bid_c": close})
    second_week = np.asarray(stamps > pd.Timestamp("2021-03-06", tz="UTC"))
    first = int(np.argmax(second_week))                                 # the bar that closes at 23:00 on Sunday
    # The week opens 12 pips above Friday's close of 1.1020.
    frame.loc[second_week, ["bid_o", "bid_c"]] = 1.1032
    frame.loc[second_week, "bid_h"] = 1.1040
    frame.loc[second_week, "bid_l"] = 1.1025
    gap_fade = signal_directions("weekend_gap", {"min_gap_pips": 10, "follow": 0}, frame)
    assert gap_fade[first] == -1 and np.count_nonzero(gap_fade) == 1   # only the first bar of the week, toward closing the gap
    assert signal_directions("weekend_gap", {"min_gap_pips": 10, "follow": 1}, frame)[first] == 1
    assert not signal_directions("weekend_gap", {"min_gap_pips": 20, "follow": 0}, frame).any()

    # Last week's range was 1.1000 to 1.1050. Nothing in the first week has a week before it.
    week = signal_directions("prev_week_break", {"buffer_pips": 0, "follow": 1}, frame)
    assert not week.any()
    frame.loc[frame.index[-3], "bid_c"] = 1.1060                        # above last week's high
    frame.loc[frame.index[-2], "bid_c"] = 1.0990                        # below last week's low
    week = signal_directions("prev_week_break", {"buffer_pips": 0, "follow": 1}, frame)
    assert week[-3:].tolist() == [1, -1, 0] and not week[:-3].any()
    assert signal_directions("prev_week_break", {"buffer_pips": 0, "follow": 0}, frame)[-3:].tolist() == [-1, 1, 0]
    assert signal_directions("prev_week_break", {"buffer_pips": 20, "follow": 1}, frame)[-3:].tolist() == [0, 0, 0]


@pytest.mark.parametrize(
    "family, params",
    [
        ("tight_spread", {"max_tenths": 12}),
        ("no_rollover", {"margin": 1}),
        ("nth_weekday", {"weekday": 4, "nth": 1}),
        ("turn_of_quarter", {"last": 3, "first": 2}),
        ("partner_move", {"lookback": 6, "threshold_pips": 8, "follow": 1}),
        ("prev_week_break", {"buffer_pips": 5, "follow": 1}),
        ("weekend_gap", {"min_gap_pips": 2, "follow": 0}),
    ],
)
def test_no_new_block_uses_a_later_bar(family, params):
    stamps = _hours("2021-01-04 01:00", "2021-05-01 00:00")
    rng = np.random.default_rng(21)
    close = 1.2 + np.cumsum(rng.normal(0, 0.0006, len(stamps)))
    open_ = np.concatenate([[close[0]], close[:-1]]) + rng.normal(0, 0.0003, len(stamps))
    frame = pd.DataFrame({
        "close_time": stamps, "bid_o": open_, "bid_c": close, "bid_h": np.maximum(open_, close) + 0.0004, "bid_l": np.minimum(open_, close) - 0.0004,
        "ask_c": close + rng.choice([0.00008, 0.00012, 0.0002], len(stamps)), "gu_mid": 1.38 + np.cumsum(rng.normal(0, 0.0006, len(stamps))),
    })
    full = signal_directions(family, params, frame)
    assert full.any()
    for cut in (300, 977, 1500, len(stamps) - 1):
        assert np.array_equal(signal_directions(family, params, frame.iloc[:cut].reset_index(drop=True)), full[:cut]), (family, cut)


@pytest.fixture(scope="module")
def pair_contexts():
    """A rising euro market and a rising pound market, three periods each, with M15 and H1 bars."""
    periods = tuple(Fold(f"s{year}", _dt(year, 1, 31, 23, 59, 59), _dt(year, 2, 1), _dt(year, 3, 28, 23, 59, 59)) for year in (2019, 2020, 2021))
    built = {}
    for instrument, seed in (("EUR_USD", 60), ("GBP_USD", 160)):
        tape = pd.concat([_tape(seed + index, 85 * 288, _dt(year, 1, 10), drift=1) for index, year in enumerate((2019, 2020, 2021))], ignore_index=True)
        built[instrument] = DiscoveryContext({"M5": tape, "H1": _hourly(tape)}, tape, m1=_m1_of(tape), folds=periods, instrument=instrument)
    return built


def test_a_stop_sized_to_the_recent_range(pair_contexts):
    context = pair_contexts["EUR_USD"]
    fixed = _clock(8, 1)
    sized = make_candidate("clock", "H1", {"hour": 8, "side": 1}, None, stop_pips=60, reward_risk="2.0", hold=240, range_stop=15)
    # One variant, one id: the fixed stop is not used with a range stop, so it is recorded as 30 whatever was given.
    assert sized["range_stop"] == 15 and sized["stop_pips"] == 30 and sized["candidate_hash"] != fixed["candidate_hash"]
    assert make_candidate("clock", "H1", {"hour": 8, "side": 1}, None, stop_pips=90, reward_risk="2.0", hold=240, range_stop=15)["candidate_hash"] == sized["candidate_hash"]
    assert make_candidate("clock", "H1", {"hour": 8, "side": 1}, None, stop_pips=60, reward_risk="3.0", hold=240, range_stop=0)["candidate_hash"] == fixed["candidate_hash"]   # ids from before are unchanged
    with pytest.raises(SpecError):
        make_candidate("clock", "H1", {"hour": 8, "side": 1}, None, stop_pips=60, reward_risk="2.0", hold=240, range_stop=12)
    assert RANGE_STOPS == (0, 10, 15, 20, 30)

    assert context.stop_distances(fixed) is None
    distances = context.stop_distances(sized)
    frame = context.signals["H1"].frame
    high, low, close = (frame[name].to_numpy(dtype=float) for name in ("bid_h", "bid_l", "bid_c"))
    before = np.concatenate([[close[0]], close[:-1]])
    true_range = np.maximum(high - low, np.maximum(np.abs(high - before), np.abs(low - before)))
    average = pd.Series(true_range).rolling(14, min_periods=14).mean().to_numpy()
    expected = np.round(np.clip(average * 1.5, 0.0005, 0.0120), 5)
    assert np.allclose(distances[13:], expected[13:]) and np.allclose(distances[:13], 0.0030)       # before 14 bars exist: the fixed 30 pips
    assert 0.0005 <= distances.min() and distances.max() <= 0.0120 and len(set(distances[13:].tolist())) > 10
    # Twice the multiple, twice the stop (inside the limits).
    doubled = context.stop_distances({**sized, "range_stop": 30})
    inside = (expected * 2 < 0.0120) & np.isfinite(average)
    assert np.allclose(doubled[inside], np.round(average[inside] * 3.0, 5))

    result = context.evaluate(sized, keep_trades=True)
    assert result["range_stop"] == 15 and result["closed_trades"] > 100 and result["m1"]["unresolved"] == 0
    allowed = {f"{value:.5f}" for value in distances.tolist()}
    stops = set()
    for trade in result["trades"]:
        entry, stop, target = Decimal(trade["entry_price"]), Decimal(trade["stop_price"]), Decimal(trade["target_price"])
        distance = abs(entry - stop)
        stops.add(distance)
        assert f"{distance:.5f}" in allowed                                   # the stop the order carried is the one the range gave
        assert abs(target - entry) == (distance * 2).quantize(Decimal("0.00001"))   # the target is the reward-to-risk multiple of that stop
    assert len(stops) > 5                                                       # it varies from trade to trade
    # The fixed-stop version of the same signal carries one stop on every trade.
    plain = context.evaluate(fixed, keep_trades=True)
    assert {abs(Decimal(trade["entry_price"]) - Decimal(trade["stop_price"])) for trade in plain["trades"]} == {Decimal("0.00600")}

    # The model may ask for one; a value off the list moves to the nearest.
    reply = json.dumps({"name": "range_sized", "reason": "A stop that follows how far price has been moving.", "variants": [{"family": "clock", "timeframe": "H1", "params": {"hour": 9, "side": 1}, "calendar": {}, "direction": "both", "stop_pips": 45, "range_stop": 14, "reward_risk": "2.0", "hold": 240}]})
    assert parse_idea(reply)["candidates"][0]["range_stop"] == 15
    # M5 signals are not part of the loop.
    assert "M5" not in LOOP_TIMEFRAMES
    assert parse_idea(reply.replace('"H1"', '"M5"')) is None


def test_the_loop_takes_the_pairs_in_turn_and_carries_what_passes(pair_contexts, tmp_path, monkeypatch):
    monkeypatch.setattr(autoscreen, "backlog_ideas", lambda: [("morning", "Buy every morning in the rising test markets, to see the loop run.", lambda: [_clock(8, 1), _clock(8, 0)])])
    said = []
    summary = run_auto(None, out_dir=tmp_path, max_ideas=2, transport=None, contexts=pair_contexts, use_sampler=False, say=said.append)
    lines = [json.loads(line) for line in (tmp_path / "auto_index.jsonl").read_text(encoding="utf-8").splitlines()]
    # The written idea runs on the euro and passes; what passed is carried to the pound at once; then the written
    # idea runs on the pound, where only the variant not already carried is new.
    assert [(line["origin"], line["instrument"], line["name"].split("_")[0], line["variants"]) for line in lines] == [
        ("backlog", "EUR_USD", "morning", 2),
        ("crosspair", "GBP_USD", "carried", 1),
        ("backlog", "GBP_USD", "morning", 1),
    ]
    assert lines[0]["passed"] == 1 and lines[1]["passed"] == 1 and lines[1]["seq"] == -1 and lines[2]["name"] == "morning_gbp_usd"
    assert summary["by_origin"] == {"backlog": 2, "model": 0, "sampler": 0, "refine": 0, "crosspair": 1}
    assert lines[0]["best_r"] > 0 and lines[2]["best_r"] < 0                   # the selling variant alone, on the pound

    # After the written ideas the pairs take blocks of turns.
    seen = []

    def sample(seq, seed=17, known=frozenset(), instrument="EUR_USD"):
        seen.append((seq, instrument))
        return {"name": f"sample_{seq}", "reason": "A fixed side at a fixed hour, for the test.", "candidates": [make_candidate("clock", "H1", {"hour": seq % 24, "side": 0}, None, stop_pips=120, reward_risk="1.0", hold=60, instrument=instrument)]}

    monkeypatch.setattr(autoscreen, "sampled_idea", sample)
    monkeypatch.setattr(autoscreen, "refined_idea", lambda seq, out_dir, known=frozenset(), seed=17, instrument="EUR_USD": None)
    run_auto(None, out_dir=tmp_path, max_ideas=2 * PAIR_BLOCK, transport=None, contexts=pair_contexts, say=said.append)
    turns = dict(seen)
    assert sorted(turns) == list(range(2, 2 + 2 * PAIR_BLOCK))
    assert all(turns[seq] == ("EUR_USD", "GBP_USD")[(seq // PAIR_BLOCK) % 2] for seq in turns)
    assert {turns[seq] for seq in turns} == {"EUR_USD", "GBP_USD"}

    # The scoreboard counts every judged variant once, under each of its blocks.
    board = {row["block"]: row for row in block_scoreboard(tmp_path)}
    clock = board["clock"]
    assert set(board) == {"clock"} and clock["judged"] == 4 + 2 * PAIR_BLOCK
    assert clock["frequent"] == clock["judged"] and 2 <= clock["frequent_and_paying"] < clock["judged"]   # daily trades; buying pays, selling does not
    assert clock["best_r_per_month_frequent"] > 0 and clock["best_t"] > 3
    table = dashboard._scoreboard(list(board.values()))
    assert "Building blocks" in table and "<td>clock</td>" in table and "profitable per trade" in table
    assert dashboard._scoreboard([]) == ""
    page = dashboard._screen_block(dashboard.load_screen(tmp_path))
    assert "<th>Pair</th>" in page and "GBP/USD" in page and "EUR/USD" in page and "same settings on another pair" in page
