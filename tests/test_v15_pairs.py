"""V1.5.8: a second pair in the simulator and the screen, and the same idea carried to it unchanged.

Synthetic tapes only. Nothing here reads the data snapshot.
"""

from __future__ import annotations

import json
from datetime import timedelta
from decimal import Decimal

import pandas as pd
import pytest

from test_v15_book import _clock, _dt, _hourly, _m1_of, _tape

from atlas.atlas_core.instruments import assert_simulated_instrument
from atlas.atlas_core.interfaces import OrderIntent
from atlas.atlas_core.splits import Fold
from atlas.execution import SimConfig, simulate
from atlas.local_research import autoscreen
from atlas.local_research.autoscreen import closest_so_far, run_auto
from atlas.local_research.crosspair import on_pair, run_crosspair, sources
from atlas.local_research.dsl import SpecError
from atlas.local_research.evaluate import DiscoveryContext, make_candidate
from atlas.local_research.screen import screened_hashes


def _periods():
    return tuple(Fold(f"s{year}", _dt(year, 1, 31, 23, 59, 59), _dt(year, 2, 1), _dt(year, 3, 28, 23, 59, 59)) for year in (2019, 2020, 2021))


def _context(seed: int, drift: int, instrument: str) -> DiscoveryContext:
    chunks = [_tape(seed + index, 85 * 288, _dt(year, 1, 10), drift=drift) for index, year in enumerate((2019, 2020, 2021))]
    tape = pd.concat(chunks, ignore_index=True)
    return DiscoveryContext({"M5": tape, "H1": _hourly(tape)}, tape, m1=_m1_of(tape), folds=_periods(), instrument=instrument)


@pytest.fixture(scope="module")
def euro():
    return _context(60, 1, "EUR_USD")


@pytest.fixture(scope="module")
def pound_rising():
    return _context(160, 1, "GBP_USD")


@pytest.fixture(scope="module")
def pound_flat():
    return _context(260, 0, "GBP_USD")


def test_the_simulator_runs_a_dollar_pair_and_refuses_what_it_cannot_convert():
    tape = _tape(5, 600, _dt(2021, 3, 1), drift=1)
    hold = timedelta(minutes=60)

    def order(pair):
        return OrderIntent(_dt(2021, 3, 1, 2), pair, 1, Decimal("0.0030"), Decimal("0.0090"), hold, "s", "m", "M5")

    as_euro = simulate(tape, [order("EUR_USD")], SimConfig())
    as_pound = simulate(tape, [order("GBP_USD")], SimConfig(), instrument="GBP_USD")
    # The pair is a label on the candles: the same candles and the same order give the same trade.
    assert len(as_euro.trades) == len(as_pound.trades) == 1 and as_euro.trades[0].pnl == as_pound.trades[0].pnl
    # An order for a pair other than the tape's is rejected, in either direction. Without a pair the tape is EUR_USD, as before.
    assert simulate(tape, [order("GBP_USD")], SimConfig()).rejections[0].reason == "NON_EXECUTION_INSTRUMENT"
    assert simulate(tape, [order("EUR_USD")], SimConfig(), instrument="GBP_USD").rejections[0].reason == "NON_EXECUTION_INSTRUMENT"
    # EUR_GBP profit is in pounds. It is refused, not approximated.
    with pytest.raises(ValueError):
        simulate(tape, [order("EUR_GBP")], SimConfig(), instrument="EUR_GBP")
    with pytest.raises(ValueError):
        assert_simulated_instrument("EUR_GBP")
    with pytest.raises(ValueError):
        assert_simulated_instrument("USD_JPY")
    assert assert_simulated_instrument("GBP_USD") == "GBP_USD"


def test_a_candidate_carries_its_pair_and_old_ids_are_unchanged(euro, pound_rising):
    home = _clock(8, 1)
    away = on_pair(home, "GBP_USD")
    assert home["instrument"] == "EUR_USD" and away["instrument"] == "GBP_USD" and home["candidate_hash"] != away["candidate_hash"]
    assert make_candidate("clock", "H1", {"hour": 8, "side": 1}, None, stop_pips=60, reward_risk="3.0", hold=240, instrument="EUR_USD")["candidate_hash"] == home["candidate_hash"]
    assert {key: away[key] for key in ("family", "timeframe", "params", "calendar", "stop_pips", "reward_risk", "hold", "direction")} == {key: home[key] for key in ("family", "timeframe", "params", "calendar", "stop_pips", "reward_risk", "hold", "direction")}
    with pytest.raises(ValueError):
        on_pair(home, "EUR_GBP")
    # A context holds one pair's candles and evaluates only that pair's candidates.
    result = pound_rising.evaluate(away)
    assert result["instrument"] == "GBP_USD" and result["candidate_hash"] == away["candidate_hash"] and result["closed_trades"] > 60 and result["m1"]["unresolved"] == 0
    with pytest.raises(SpecError):
        pound_rising.evaluate(home)
    with pytest.raises(SpecError):
        euro.evaluate(away)


def test_the_closest_ideas_are_carried_to_the_other_pair_unchanged(euro, pound_rising, pound_flat, tmp_path, monkeypatch):
    monkeypatch.setattr(autoscreen, "backlog_ideas", lambda: [("morning", "Buy every morning in the rising test market, to see the loop run.", lambda: [_clock(8, 1), _clock(8, 0)])])
    run_auto(None, out_dir=tmp_path, max_ideas=1, transport=None, context=euro, use_sampler=False, say=lambda line: None)
    carried = sources(tmp_path, 5)
    # What passed at home comes first; the closest idea's best version is the same variant and is not carried twice.
    assert len(carried) == 1 and carried[0]["passed_at_home"] and carried[0]["variant"]["params"] == {"hour": 8, "side": 1}

    # A pound market with no drift: the idea does not carry over.
    flat = run_crosspair(None, instrument="GBP_USD", out_dir=tmp_path, context=pound_flat, say=lambda line: None)
    assert flat["carried"] == 1 and flat["rows"][0]["passed"] is False and flat["rows"][0]["settings"]["params"] == {"hour": 8, "side": 1}
    stored = json.loads((tmp_path / "crosspair_gbp_usd.json").read_text(encoding="utf-8"))
    assert stored["rows"][0]["idea"] == "00000_morning" and stored["instrument"] == "GBP_USD"
    # It counts toward everything screened, and it is filed as its own kind of idea.
    assert len(screened_hashes(tmp_path / "screen_log.jsonl")) == 3
    lines = [json.loads(line) for line in (tmp_path / "auto_index.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[-1]["origin"] == "crosspair" and lines[-1]["seq"] == -1 and lines[-1]["instrument"] == "GBP_USD" and lines[0]["instrument"] == "EUR_USD"
    assert (tmp_path / lines[-1]["report"]).exists()
    # Already carried: nothing new to do.
    assert run_crosspair(None, instrument="GBP_USD", out_dir=tmp_path, context=pound_flat, say=lambda line: None)["carried"] == 0

    # The home loop refines only its own pair, and its numbering is not disturbed by the carried idea.
    assert [row["name"] for row in closest_so_far(tmp_path)] == ["morning"]
    monkeypatch.setattr(autoscreen, "backlog_ideas", lambda: [])
    monkeypatch.setattr(autoscreen, "sampled_idea", lambda seq, seed=17, known=frozenset(), instrument="EUR_USD": {"name": f"sample_{seq}", "reason": "A fixed side at a fixed hour, for the test.", "candidates": [_clock(11, 1)]})
    run_auto(None, out_dir=tmp_path, max_ideas=1, transport=None, context=euro, say=lambda line: None)
    assert json.loads((tmp_path / "auto_index.jsonl").read_text(encoding="utf-8").splitlines()[-1])["seq"] == 1

    # In a pound market that rises like the euro one, the same settings pass there too.
    other = tmp_path / "second"
    monkeypatch.setattr(autoscreen, "backlog_ideas", lambda: [("morning", "Buy every morning in the rising test market, to see the loop run.", lambda: [_clock(8, 1)])])
    run_auto(None, out_dir=other, max_ideas=1, transport=None, context=euro, use_sampler=False, say=lambda line: None)
    rising = run_crosspair(None, instrument="GBP_USD", out_dir=other, context=pound_rising, say=lambda line: None)
    assert rising["rows"][0]["passed"] is True and rising["rows"][0]["positive_in_every_period"] and rising["rows"][0]["r_per_month"] > 0
