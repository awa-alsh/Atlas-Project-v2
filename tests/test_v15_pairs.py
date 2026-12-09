"""Pairs. V1.5.8 let the screen simulate GBP_USD; V2.0.2 withdrew that.

EUR_USD is the only pair that is simulated and traded. GBP_USD and EUR_GBP are
support pairs: their candles feed signals, and nothing is simulated on them.
The tests of the two-pair screen that stood here were rewritten for that rule
on 9 December 2026 (docs/DECISIONS.md, "Decisions for V2.0").

Synthetic tapes only. Nothing here reads the data snapshot.
"""

from __future__ import annotations

import json
from datetime import timedelta
from decimal import Decimal

import pandas as pd
import pytest

from test_v15_book import _clock, _dt, _hourly, _m1_of, _tape

from atlas.atlas_core.instruments import SUPPORT_INSTRUMENTS, TRADED_INSTRUMENTS, assert_simulated_instrument
from atlas.atlas_core.interfaces import OrderIntent
from atlas.atlas_core.splits import Fold
from atlas.execution import SimConfig, simulate
from atlas.local_research import autoscreen
from atlas.local_research.autoscreen import LOOP_INSTRUMENTS, closest_so_far, run_auto
from atlas.local_research.crosspair import on_pair, run_crosspair, sources
from atlas.local_research.evaluate import DiscoveryContext, make_candidate
from atlas.local_research.screen import screened_hashes


def _periods():
    return tuple(Fold(f"s{year}", _dt(year, 1, 31, 23, 59, 59), _dt(year, 2, 1), _dt(year, 3, 28, 23, 59, 59)) for year in (2019, 2020, 2021))


def _frames(seed: int, drift: int):
    chunks = [_tape(seed + index, 85 * 288, _dt(year, 1, 10), drift=drift) for index, year in enumerate((2019, 2020, 2021))]
    tape = pd.concat(chunks, ignore_index=True)
    return tape, {"M5": tape, "H1": _hourly(tape)}


@pytest.fixture(scope="module")
def euro():
    tape, frames = _frames(60, 1)
    return DiscoveryContext(frames, tape, m1=_m1_of(tape), folds=_periods(), instrument="EUR_USD")


def test_only_the_euro_is_simulated_and_the_support_pairs_are_refused():
    assert TRADED_INSTRUMENTS == ("EUR_USD",) and set(SUPPORT_INSTRUMENTS) == {"GBP_USD", "EUR_GBP"}
    assert LOOP_INSTRUMENTS == ("EUR_USD",)
    tape = _tape(5, 600, _dt(2021, 3, 1), drift=1)
    hold = timedelta(minutes=60)

    def order(pair):
        return OrderIntent(_dt(2021, 3, 1, 2), pair, 1, Decimal("0.0030"), Decimal("0.0090"), hold, "s", "m", "M5")

    as_euro = simulate(tape, [order("EUR_USD")], SimConfig())
    assert len(as_euro.trades) == 1
    # An order for a support pair on the euro tape is rejected and nothing is traded.
    for pair in ("GBP_USD", "EUR_GBP"):
        refused = simulate(tape, [order(pair)], SimConfig())
        assert not refused.trades and refused.rejections[0].reason == "NON_EXECUTION_INSTRUMENT"
        # A tape cannot be declared to be a support pair's either.
        with pytest.raises(ValueError):
            simulate(tape, [order(pair)], SimConfig(), instrument=pair)
        with pytest.raises(ValueError):
            assert_simulated_instrument(pair)
    with pytest.raises(ValueError):
        assert_simulated_instrument("USD_JPY")
    assert assert_simulated_instrument("EUR_USD") == "EUR_USD"


def test_no_candidate_or_context_is_built_on_a_support_pair_and_old_ids_are_unchanged(euro):
    home = _clock(8, 1)
    assert home["instrument"] == "EUR_USD"
    # Naming the euro explicitly gives the id a candidate has always had.
    assert make_candidate("clock", "H1", {"hour": 8, "side": 1}, None, stop_pips=60, reward_risk="3.0", hold=240, instrument="EUR_USD")["candidate_hash"] == home["candidate_hash"]
    for pair in ("GBP_USD", "EUR_GBP"):
        with pytest.raises(ValueError):
            make_candidate("clock", "H1", {"hour": 8, "side": 1}, None, stop_pips=60, reward_risk="3.0", hold=240, instrument=pair)
        with pytest.raises(ValueError):
            on_pair(home, pair)
        tape, frames = _frames(160, 1)
        with pytest.raises(ValueError):
            DiscoveryContext(frames, tape, m1=_m1_of(tape), folds=_periods(), instrument=pair)
    assert euro.evaluate(home)["instrument"] == "EUR_USD"


def test_the_loop_runs_on_the_euro_alone_and_nothing_is_carried_to_another_pair(euro, tmp_path, monkeypatch):
    monkeypatch.setattr(autoscreen, "backlog_ideas", lambda: [("morning", "Buy every morning in the rising test market, to see the loop run.", lambda: [_clock(8, 1), _clock(8, 0)])])
    summary = run_auto(None, out_dir=tmp_path, max_ideas=1, transport=None, context=euro, use_sampler=False, say=lambda line: None)
    assert summary["by_origin"]["crosspair"] == 0
    carried = sources(tmp_path, 5)
    # What passed at home is still listed first; the closest idea's best version is the same variant and is not listed twice.
    assert len(carried) == 1 and carried[0]["passed_at_home"] and carried[0]["variant"]["params"] == {"hour": 8, "side": 1}

    # Carrying it to a support pair is refused, and nothing is added to what was screened.
    with pytest.raises(ValueError):
        run_crosspair(None, instrument="GBP_USD", out_dir=tmp_path, context=euro, say=lambda line: None)
    assert len(screened_hashes(tmp_path / "screen_log.jsonl")) == 2
    lines = [json.loads(line) for line in (tmp_path / "auto_index.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [line["instrument"] for line in lines] == ["EUR_USD"] and not (tmp_path / "crosspair_gbp_usd.json").exists()

    # The loop goes on with its own pair and its own numbering.
    assert [row["name"] for row in closest_so_far(tmp_path)] == ["morning"]
    monkeypatch.setattr(autoscreen, "backlog_ideas", lambda: [])
    monkeypatch.setattr(autoscreen, "sampled_idea", lambda seq, seed=17, known=frozenset(), instrument="EUR_USD": {"name": f"sample_{seq}", "reason": "A fixed side at a fixed hour, for the test.", "candidates": [_clock(11, 1)]})
    run_auto(None, out_dir=tmp_path, max_ideas=1, transport=None, context=euro, say=lambda line: None)
    last = json.loads((tmp_path / "auto_index.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last["seq"] == 1 and last["instrument"] == "EUR_USD"
