"""V1.5.9 and V1.5.10: the book of passed variants, its risk and halt, and the per-variant measures.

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

from atlas.atlas_core.splits import Fold
from atlas.atlas_core.stops import price_ticks
from atlas.atlas_core.timealign import ns
from atlas.local_research import book, dashboard
from atlas.local_research.book import BASE_RISK, admit, build_book, combine_curves, correlation, over_cap, passed_variants, simulate_book, size_book
from atlas.local_research.evaluate import DiscoveryContext, make_candidate
from atlas.local_research.screen import screen_and_record, screen_idea

UTC = timezone.utc
M5 = timedelta(minutes=5)


def _dt(*parts) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def _tape(seed: int, bars: int, start: datetime, drift: int = 0) -> pd.DataFrame:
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
def tapes():
    """One market that drifts up, as one continuous window of two months and as three separate periods."""
    chunks = [_tape(60 + index, 85 * 288, _dt(year, 1, 10), drift=1) for index, year in enumerate((2019, 2020, 2021))]
    tape = pd.concat(chunks, ignore_index=True)
    frames = {"M5": tape, "H1": _hourly(tape)}
    single = DiscoveryContext(frames, tape, m1=_m1_of(tape), folds=(Fold("b2019", _dt(2019, 1, 31, 23, 59, 59), _dt(2019, 2, 1), _dt(2019, 3, 28, 23, 59, 59)),))
    periods = tuple(Fold(f"s{year}", _dt(year, 1, 31, 23, 59, 59), _dt(year, 2, 1), _dt(year, 3, 28, 23, 59, 59)) for year in (2019, 2020, 2021))
    return {"EUR_USD": single}, DiscoveryContext(frames, tape, m1=_m1_of(tape), folds=periods)


@pytest.fixture(scope="module")
def four_months():
    """The same kind of market as one window of four calendar months, enough to measure how two members move together."""
    tape = _tape(71, 85 * 288, _dt(2019, 1, 10), drift=1)
    window = Fold("b2019", _dt(2019, 1, 10, 23, 59, 59), _dt(2019, 1, 11), _dt(2019, 4, 3, 23, 59, 59))
    return {"EUR_USD": DiscoveryContext({"M5": tape, "H1": _hourly(tape)}, tape, m1=_m1_of(tape), folds=(window,))}


def _clock(hour: int, side: int, **shape) -> dict:
    exit_ = {"stop_pips": 60, "reward_risk": "3.0", "hold": 240, **shape}
    return make_candidate("clock", "H1", {"hour": hour, "side": side}, None, **exit_)


def test_book_equity_is_the_sum_of_what_its_members_made(tapes):
    contexts, _ = tapes
    morning, evening = _clock(8, 1), _clock(15, 1)           # 08:00-12:00 and 15:00-19:00: never open together
    alone = [simulate_book(contexts, [member], BASE_RISK) for member in (morning, evening)]
    both = simulate_book(contexts, [morning, evening], BASE_RISK)
    assert both["members"] == 2 and both["closed_trades"] == alone[0]["closed_trades"] + alone[1]["closed_trades"] > 60
    assert both["total_return"] == pytest.approx(alone[0]["total_return"] + alone[1]["total_return"], abs=1e-9)
    assert [item["total_return"] for item in both["contributions"]] == pytest.approx([alone[0]["total_return"], alone[1]["total_return"]])
    assert both["orders_refused_by_cap"] == 0 and both["cap_breaches_left"] == 0 and both["stopped_at_halt"] is None and both["m1_unresolved"] == 0
    assert both["months"] == 2 and len(both["monthly_returns"]) == 2 and both["monthly"] > 0 and both["positive_months"] == 2
    assert both["trades_per_month"] == pytest.approx(both["closed_trades"] / 2)
    # R per month: what was made, in multiples of the amount risked per trade.
    assert both["r_per_month"] == pytest.approx(both["total_return"] / float(BASE_RISK) / 2)
    # Twice the risk on the same trades: about twice the return and a deeper fall.
    double = simulate_book(contexts, [morning, evening], BASE_RISK * 2)
    assert double["total_return"] == pytest.approx(2 * both["total_return"], rel=0.05) and double["max_drawdown"] >= both["max_drawdown"]
    empty = simulate_book(contexts, [], BASE_RISK)
    assert empty["members"] == 0 and empty["monthly"] == 0.0 and empty["closed_trades"] == 0


def test_combine_curves_adds_profit_at_every_instant():
    first = (np.asarray([0, 10, 20], dtype=np.int64), np.asarray([1000, 1010, 990], dtype=np.int64))
    second = (np.asarray([5, 10, 30], dtype=np.int64), np.asarray([1000, 1005, 1020], dtype=np.int64))
    grid, total = combine_curves([first, second], 1000)
    assert grid.tolist() == [0, 5, 10, 20, 30]
    assert total.tolist() == [1000, 1000, 1015, 995, 1010]      # before a curve starts it has made nothing; after its last point it holds
    assert combine_curves([], 1000)[0].size == 0


def test_no_more_than_the_cap_are_open_at_once(tapes):
    contexts, _ = tapes
    long_hold, inside = _clock(8, 1, hold=480), _clock(9, 1)   # 08:00-16:00, and 09:00-13:00 inside it
    free = simulate_book(contexts, [long_hold, inside], BASE_RISK, max_open=2)
    capped = simulate_book(contexts, [long_hold, inside], BASE_RISK, max_open=1)
    assert free["orders_refused_by_cap"] == 0 and free["contributions"][1]["closed_trades"] > 30
    # With room for one, the member admitted first keeps its trades and the other never gets in.
    assert capped["contributions"][0]["closed_trades"] == free["contributions"][0]["closed_trades"]
    assert capped["contributions"][1]["closed_trades"] == 0 and capped["contributions"][1]["orders_refused"] > 30
    assert capped["orders_refused_by_cap"] == capped["contributions"][1]["orders_refused"] and capped["cap_breaches_left"] == 0
    assert capped["total_return"] == pytest.approx(simulate_book(contexts, [long_hold], BASE_RISK)["total_return"])

    class _Trade:
        def __init__(self, start, end):
            self.entry_time, self.exit_time, self.decision_time = _dt(2021, 1, 1, start), _dt(2021, 1, 1, end), _dt(2021, 1, 1, start)

    class _Result:
        def __init__(self, *spans):
            self.trades = [_Trade(*span) for span in spans]

    # Three members, room for two: the third to arrive is refused; a position that closes frees its place at once.
    refused = over_cap([_Result((1, 5)), _Result((2, 6)), _Result((3, 4), (5, 7))], 2)
    assert set(refused) == {2} and refused[2] == {_dt(2021, 1, 1, 3)}
    assert over_cap([_Result((1, 5)), _Result((5, 6))], 1) == {}


def test_nothing_new_is_opened_once_the_book_is_fifteen_percent_down(tapes):
    contexts, _ = tapes
    losers = [_clock(8, 0), _clock(15, 0)]                    # selling into a rising market
    free = simulate_book(contexts, losers, Decimal("0.02"), halt=1.0)
    halted = simulate_book(contexts, losers, Decimal("0.02"))
    assert free["max_drawdown"] > 0.25 and free["stopped_at_halt"] is None
    assert halted["stopped_at_halt"] is not None and halted["closed_trades"] < free["closed_trades"]
    assert 0.15 <= halted["max_drawdown"] < 0.20              # it stops near 15%; a position already open may add a little
    stop = datetime.fromisoformat(halted["stopped_at_halt"])
    # At a risk that never reaches the limit the halt changes nothing.
    small = simulate_book(contexts, losers, BASE_RISK)
    assert small["stopped_at_halt"] is None and small["max_drawdown"] < 0.15 and stop > _dt(2019, 2, 1)


def test_risk_is_the_largest_step_that_keeps_the_fall_inside_the_target(tapes):
    contexts, _ = tapes
    members = [_clock(8, 1), _clock(15, 0)]                   # one winner, one loser: the book has a real fall
    base = simulate_book(contexts, members, BASE_RISK)
    target = base["max_drawdown"] * 2.2                       # 0.25% is five steps of 0.05%
    sizing = size_book(contexts, members, target=target)
    steps = sizing["steps"]
    assert 5 < steps < 40 and sizing["risk_per_trade"] == pytest.approx(steps * 0.0005)
    assert sizing["worst_fall_at_that_risk"] <= target
    assert simulate_book(contexts, members, Decimal("0.0005") * (steps + 1))["max_drawdown"] > target
    # A book that barely falls takes the cap; an empty book takes nothing.
    assert size_book(contexts, [_clock(8, 1)], target=0.5)["steps"] == 40
    assert size_book(contexts, [])["steps"] == 0


def test_a_variant_that_moves_with_the_book_is_left_out(four_months):
    contexts = four_months
    first, twin, other = _clock(8, 1), _clock(8, 1, stop_pips=90), _clock(15, 0)
    members, left_out = admit(contexts, [twin, other, first])
    kept = [member["candidate_hash"] for member in members]
    # Ordered by R per month; the twin of the best one adds nothing new; the loser is unrelated and stays in the order.
    assert len(left_out) == 1 and left_out[0]["correlation_with_book"] > 0.6
    assert {left_out[0]["candidate_hash"], kept[0]} == {first["candidate_hash"], twin["candidate_hash"]}
    assert kept[-1] == other["candidate_hash"] and members[0]["solo_r_per_month"] > 0 > members[-1]["solo_r_per_month"]
    assert correlation([0.01, 0.02, 0.03], [0.02, 0.04, 0.06]) == pytest.approx(1.0)
    assert correlation([0.01, 0.02, 0.03], [0.0, 0.0, 0.0]) is None and correlation([0.01], [0.02]) is None


def test_every_judged_variant_carries_trades_and_r_per_month_and_its_link_to_the_book(tapes):
    _, periods = tapes
    winner, thin = _clock(8, 1), make_candidate("clock", "H1", {"hour": 8, "side": 1}, {"weekday": 0}, stop_pips=60, reward_risk="3.0", hold=240)
    plain = screen_idea(periods, [winner, thin])
    rows = {row["candidate_hash"]: row for row in plain["variants"]}
    good = rows[winner["candidate_hash"]]
    assert good["trades_per_month"] == pytest.approx(good["closed_trades"] / good["months"]) and good["months"] == 6
    assert good["r_per_month"] == pytest.approx(good["per_trade_r"] * good["trades_per_month"]) and good["r_per_month"] > 0
    assert len(good["monthly_returns"]) == 6 and good["correlation_with_book"] is None      # no book yet
    # Too few trades to be judged: none of the measures exist.
    rare = rows[thin["candidate_hash"]]
    assert rare["trades_per_month"] is None and rare["r_per_month"] is None and rare["monthly_returns"] is None and rare["t"] is None
    # With a book, the correlation of the variant's months with the book's months is stored.
    linked = screen_idea(periods, [winner], book_monthly=good["monthly_returns"])["variants"][0]
    assert linked["correlation_with_book"] == pytest.approx(1.0)


def test_only_what_passed_enters_the_book_and_the_page_leads_with_it(tapes, tmp_path):
    contexts, periods = tapes
    screen_dir = tmp_path / "screen"
    # Nothing screened: an empty book, reported as empty.
    body = build_book(None, screen_dir, contexts=contexts, say=lambda line: None)
    assert body["passed_the_screen"] == 0 and body["members"] == [] and body["book"] is None and "closest_as_if_a_book" not in body
    state = dashboard.load_screen(screen_dir)
    assert "has not run yet" in dashboard._screen_block(state)

    screen_and_record(periods, "morning", "Buy every morning in the rising test market.", [_clock(8, 1), _clock(8, 0)], screen_dir)
    assert [row["candidate_hash"] for row in passed_variants(screen_dir)] == [_clock(8, 1)["candidate_hash"]]
    closest = [{**_clock(15, 1), "name": "evening"}]
    said = []
    body = build_book(None, screen_dir, closest=closest, contexts=contexts, say=said.append)
    assert body["passed_the_screen"] == 1 and len(body["members"]) == 1 and body["members"][0]["idea"] == "morning"
    figure = body["book"]
    assert figure["sizing"]["steps"] >= 5 and figure["sized_risk"]["risk_per_trade"] == pytest.approx(figure["sizing"]["risk_per_trade"])
    assert figure["sized_risk"]["monthly"] > figure["base_risk"]["monthly"] > 0 and figure["sized_risk"]["max_drawdown"] <= 0.12
    assert body["closest_as_if_a_book"]["note"].startswith("Not a book") and body["closest_as_if_a_book"]["base_risk"]["members"] == 1
    assert "book: 1 members" in said[0]
    stored = json.loads((screen_dir / "book.json").read_text(encoding="utf-8"))
    assert stored["book"]["base_risk"]["monthly_returns"] == book.book_monthly_returns(screen_dir)
    assert passed_variants(screen_dir) == passed_variants(screen_dir) and len(passed_variants(screen_dir)) == 1   # book.json is not an idea report

    # The next idea screened is measured against the book, month for month. This test book covers two months and
    # a screened variant six, so there is nothing to compare and no number is made up.
    again = screen_and_record(periods, "later", "Buy a little later in the same market.", [_clock(9, 1)], screen_dir)
    assert again["variants"][0]["correlation_with_book"] is None
    six = again["variants"][0]["monthly_returns"]
    stored["book"]["base_risk"]["monthly_returns"] = [value * 2 for value in six]
    (screen_dir / "book.json").write_text(json.dumps(stored), encoding="utf-8")
    matched = screen_and_record(periods, "later_still", "Buy later still in the same market.", [_clock(9, 1, hold=120)], screen_dir)
    assert matched["variants"][0]["correlation_with_book"] is not None and -1.0 <= matched["variants"][0]["correlation_with_book"] <= 1.0
    (screen_dir / "book.json").write_text(json.dumps(body, default=str), encoding="utf-8")

    state = dashboard.load_screen(screen_dir)
    block = dashboard._screen_block(state)
    assert "Book return per month at sized risk" in block and "1 member" in block
    assert f"{figure['sized_risk']['monthly'] * 100:+.2f}%" in block and "2024 onward: not run yet" in block
    # An empty book says so, and anything shown for the closest ideas is marked as not a book.
    (screen_dir / "book.json").write_text(json.dumps({"passed_the_screen": 0, "members": [], "book": None, "closest_as_if_a_book": body["closest_as_if_a_book"]}), encoding="utf-8")
    block = dashboard._screen_block(dashboard.load_screen(screen_dir))
    assert "The book is empty" in block and "not a book" in block.lower() and "0.00%" in block
