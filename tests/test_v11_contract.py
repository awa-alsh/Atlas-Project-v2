"""V1.1 contract tests that do not touch a live broker."""

from __future__ import annotations

import ast
import json
import random
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atlas.atlas_core.features import (
    build_research_frame,
    build_windows,
    confirmed_pivot_low,
    log_return,
    pivot_smt_bullish,
    range_break_smt,
    triangle_residual,
)
from atlas.atlas_core.metrics import FoldMetrics, assess_folds, expected_max_sharpe, monthly_returns
from atlas.atlas_core.money import PRICE_SCALE
from atlas.atlas_core.splits import VALIDATION_START, LeakageError, assert_discovery_frame, assert_discovery_path, purge_mask
from atlas.atlas_core.timealign import UTC, candle_close_time, iter_rollovers
from atlas.data.oanda import AuthFailure, HttpResponse, OandaClient, PaginationStall, iter_candle_pages
from atlas.data.store import freeze_manifest, read_manifest, upsert_partition, write_manifest
from atlas.data.validate import classify_gaps, parse_candle_page, validate_frame
from atlas.execution import SimConfig, simulate
from atlas.hashing import content_hash
from atlas.registry.importer import ArtifactError, resolve_under
from atlas.secrets import redact

ROOT = Path(__file__).resolve().parents[1]


def _dt(text):
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def _api_candle(stamp, bid="1.10000", ask="1.10002"):
    b = Decimal(bid)
    a = Decimal(ask)
    m = (b + a) / 2
    def block(v):
        text = format(v, "f")
        return {"o": text, "h": text, "l": text, "c": text}
    return {
        "complete": True,
        "volume": 4,
        "time": stamp,
        "bid": block(b),
        "ask": block(a),
        "mid": block(m),
    }


def _frame_from_prices(times, prices, instrument="EUR_USD"):
    rows = []
    for stamp, price in zip(times, prices):
        bid = Decimal(price)
        ask = bid + Decimal("0.00002")
        mid = (bid + ask) / 2
        rows.append({
            "instrument": instrument,
            "granularity": "M1",
            "open_time": stamp,
            "close_time": stamp + timedelta(minutes=1),
            "complete": True,
            "volume": 3,
            "bid_o": bid, "bid_h": bid + Decimal("0.0001"), "bid_l": bid - Decimal("0.0001"), "bid_c": bid,
            "ask_o": ask, "ask_h": ask + Decimal("0.0001"), "ask_l": ask - Decimal("0.0001"), "ask_c": ask,
            "mid_o": mid, "mid_h": mid, "mid_l": mid, "mid_c": mid,
        })
    return pd.DataFrame(rows)


def test_pip_and_time_alignment_dst():
    assert Decimal("0.0001") * PRICE_SCALE == 10000
    before = candle_close_time(datetime(2024, 3, 8, 22, 0, tzinfo=UTC), "D")
    across = candle_close_time(datetime(2024, 3, 9, 22, 0, tzinfo=UTC), "D")
    assert before == datetime(2024, 3, 9, 22, 0, tzinfo=UTC)
    assert across == datetime(2024, 3, 10, 21, 0, tzinfo=UTC)
    rolls = dict(iter_rollovers(datetime(2024, 3, 8, tzinfo=UTC), datetime(2024, 3, 12, tzinfo=UTC)))
    assert datetime(2024, 3, 8, 22, 0, tzinfo=UTC) in rolls
    assert datetime(2024, 3, 11, 21, 0, tzinfo=UTC) in rolls
    assert all(stamp.weekday() != 6 for stamp in rolls)


def test_pagination_retry_duplicates_and_three_instruments():
    pages = []
    stamps = [
        "2020-01-06T15:00:00.000000000Z",
        "2020-01-06T15:01:00.000000000Z",
        "2020-01-06T15:02:00.000000000Z",
    ]
    first = {"instrument": "EUR_USD", "granularity": "M1", "candles": [_api_candle(stamps[0]), _api_candle(stamps[1])]}
    second = {"instrument": "EUR_USD", "granularity": "M1", "candles": [_api_candle(stamps[1]), _api_candle(stamps[2])]}

    class Transport:
        def __init__(self):
            self.calls = 0

        def send(self, method, url, headers, params, timeout):
            assert "/orders" not in url
            self.calls += 1
            if self.calls == 1:
                body = first
            elif self.calls == 2:
                body = second
            else:
                body = {"instrument": "EUR_USD", "granularity": "M1", "candles": []}
            return HttpResponse(200, json.dumps(body).encode(), {})

    transport = Transport()
    client = OandaClient("secret-token", transport=transport, sleep=lambda _s: None, rng=random.Random(1))
    got = []
    for page in iter_candle_pages(client, "EUR_USD", "M1", _dt("2020-01-06T15:00:00"), _dt("2020-01-06T16:00:00"), page_limit=2):
        got.extend(candle["time"] for candle in page["candles"])
    assert got == stamps

    class AuthTransport:
        def __init__(self):
            self.calls = 0

        def send(self, method, url, headers, params, timeout):
            self.calls += 1
            return HttpResponse(401, b"{}", {})

    auth = AuthTransport()
    sleeps = []
    failing = OandaClient("secret-token", transport=auth, sleep=sleeps.append, rng=random.Random(1))
    with pytest.raises(AuthFailure):
        failing.get_candles("EUR_USD", {"price": "MBA", "granularity": "M1", "count": 1})
    assert auth.calls == 1
    assert sleeps == []

    class RetryTransport:
        def __init__(self):
            self.calls = 0

        def send(self, method, url, headers, params, timeout):
            self.calls += 1
            if self.calls == 1:
                return HttpResponse(429, b"{}", {"Retry-After": "0"})
            return HttpResponse(200, json.dumps({"candles": []}).encode(), {})

    retry = RetryTransport()
    slept = []
    client = OandaClient("secret-token", transport=retry, sleep=slept.append, rng=random.Random(0), max_attempts=3)
    assert client.get_candles("EUR_USD", {"count": 1, "price": "M"}) == {"candles": []}
    assert retry.calls == 2 and slept

    class Stall:
        def send(self, method, url, headers, params, timeout):
            body = {"instrument": "EUR_USD", "granularity": "M1", "candles": [_api_candle(stamps[0]), _api_candle(stamps[0])]}
            return HttpResponse(200, json.dumps(body).encode(), {})

    stalling = OandaClient("secret-token", transport=Stall(), sleep=lambda _s: None, rng=random.Random(0))
    with pytest.raises(PaginationStall):
        list(iter_candle_pages(stalling, "EUR_USD", "M1", _dt("2020-01-06T15:00:00"), _dt("2020-01-06T16:00:00"), page_limit=2))

    class ShortPage:
        def __init__(self):
            self.calls = 0
            self.pages = [
                [_api_candle(stamps[0]), _api_candle("2020-01-06T15:03:00.000000000Z")],
                [_api_candle("2020-01-06T15:04:00.000000000Z")],
                [],
            ]

        def send(self, method, url, headers, params, timeout):
            body = {"instrument": "EUR_USD", "granularity": "M1", "candles": self.pages[self.calls]}
            self.calls += 1
            return HttpResponse(200, json.dumps(body).encode(), {})

    short = OandaClient("secret-token", transport=ShortPage(), sleep=lambda _s: None, rng=random.Random(0))
    collected = []
    for page in iter_candle_pages(short, "EUR_USD", "M1", _dt("2020-01-06T15:00:00"), _dt("2020-01-06T16:00:00"), page_limit=3):
        collected.extend(candle["time"] for candle in page["candles"])
    assert collected[-1] == "2020-01-06T15:04:00.000000000Z"
    assert len(collected) == 3


def test_validation_quarantine_gaps_and_roundtrip(tmp_path):
    payload = {
        "instrument": "EUR_USD",
        "granularity": "M1",
        "candles": [
            _api_candle("2020-01-07T15:00:00.000000000Z", "1.10000", "1.10002"),
            _api_candle("2020-01-07T15:00:00.000000000Z", "1.20000", "1.20002"),
            {
                "complete": True,
                "volume": 1,
                "time": "2020-01-07T15:01:00.000000000Z",
                "bid": {"o": "1.10000", "h": "1.12000", "l": "1.10000", "c": "1.11000"},
                "ask": {"o": "1.11000", "h": "1.11000", "l": "1.11000", "c": "1.11000"},
                "mid": {"o": "1.10500", "h": "1.11500", "l": "1.10500", "c": "1.11000"},
            },
        ],
    }
    parsed = parse_candle_page(payload)
    clean, bad, report = validate_frame(parsed)
    assert report["quarantine"] == 1
    assert len(clean) == 2
    assert (bad["quarantine_reason"] == "duplicate_open").all()
    prices = set(clean["bid_o"].astype(str))
    assert "1.10000" in prices or "1.10000" in {format(Decimal(str(v)), "f") for v in clean["bid_o"]}

    manifest = read_manifest(tmp_path / "manifest.json")
    manifest = upsert_partition(tmp_path / "parquet", manifest, clean)
    write_manifest(tmp_path / "manifest.json", manifest)
    stored = pd.read_parquet(next((tmp_path / "parquet").rglob("*.parquet")))
    assert str(stored["bid_o"].iloc[0]) in {"1.10000", "1.1", "1.10000"}
    freeze_manifest(tmp_path / "manifest.json")
    with pytest.raises(Exception):
        upsert_partition(tmp_path / "parquet", read_manifest(tmp_path / "manifest.json"), clean)

    friday = datetime(2024, 1, 5, 22, 0, tzinfo=UTC)
    sunday = datetime(2024, 1, 7, 22, 0, tzinfo=UTC)
    tuesday = datetime(2024, 1, 9, 15, 0, tzinfo=UTC)
    later = tuesday + timedelta(minutes=10)
    gaps = classify_gaps(pd.DataFrame({"open_time_utc": [friday, sunday, tuesday, later]}), "M1")
    kinds = set(gaps["kind"])
    assert "expected_closure" in kinds
    assert "missing_open" in kinds


def test_snapshot_does_not_open_later_years(tmp_path):
    from atlas.data.snapshot import load_snapshot
    from atlas.hashing import sha256_bytes

    frame = parse_candle_page({"instrument": "EUR_USD", "granularity": "M1", "candles": [_api_candle("2023-05-02T15:00:00.000000000Z")]})
    clean, _bad, _report = validate_frame(frame)
    root = tmp_path / "snap"
    manifest = read_manifest(root / "manifest.json")
    manifest = upsert_partition(root, manifest, clean)
    year_2024 = root / "EUR_USD" / "M1" / "2024" / "01" / "candles.parquet"
    year_2024.parent.mkdir(parents=True, exist_ok=True)
    year_2024.write_bytes(b"not-read")
    manifest["partitions"].append({"path": "EUR_USD/M1/2024/01/candles.parquet", "sha256": "unused", "rows": 1, "instrument": "EUR_USD", "granularity": "M1"})
    write_manifest(root / "manifest.json", manifest)
    opened = []

    def reader(path):
        opened.append(str(path))
        return pd.read_parquet(path)

    loaded, _manifest, paths = load_snapshot(root, "discovery", reader=reader)
    assert len(loaded) == 1
    assert all("2024" not in path for path in opened)
    assert sha256_bytes(year_2024.read_bytes()) == sha256_bytes(b"not-read")
    with pytest.raises(LeakageError):
        assert_discovery_path(year_2024)


def test_features_smt_triangle_and_causality():
    lows_a = np.array([5, 4, 3, 1], dtype=float)
    lows_b = np.array([5, 4, 3, 3], dtype=float)
    highs = np.array([6, 6, 6, 6], dtype=float)
    smt = range_break_smt(lows_a, lows_b, highs, highs, lookback=3)
    assert smt.loc[3, "bull_a"] == 1
    assert smt.loc[3, "bull_b"] == 0
    both = lows_b.copy()
    both[-1] = 2
    broken = range_break_smt(lows_a, both, highs, highs, lookback=3)
    assert broken.loc[3, "bull_a"] == 0
    tie = lows_a.copy()
    tie[-1] = 3
    tied = range_break_smt(tie, lows_b, highs, highs, lookback=3)
    assert tied.loc[3, "bull_a"] == 0

    lows = np.array([3, 2, 1, 2, 3, 4], dtype=float)
    confirmed, origin = confirmed_pivot_low(lows, 2)
    assert origin[2] == -1
    assert origin[4] == 2
    assert confirmed[4] == 1
    signal = pivot_smt_bullish(lows, lows + 1, 2)
    assert np.isnan(signal[3])

    residual = triangle_residual(np.array([1.25]), np.array([1.25]), np.array([1.0]))
    assert residual[0] == pytest.approx(0.0, abs=1e-12)
    skewed = triangle_residual(np.array([1.25]), np.array([1.25]), np.array([1.01]))
    assert skewed[0] != 0

    base = np.linspace(1.1, 1.2, 12)
    returns = log_return(base, 1)
    mutated = base.copy()
    mutated[-1] = 9
    later = log_return(mutated, 1)
    assert np.allclose(returns[:-1], later[:-1], equal_nan=True)

    start = datetime(2019, 6, 3, 10, 0, tzinfo=UTC)
    times = [start + timedelta(minutes=i) for i in range(12)]
    primary = _frame_from_prices(times, ["1.1000"] * 12)
    aux = _frame_from_prices(times, ["1.2500"] * 12, "GBP_USD")
    future = aux.copy()
    future.loc[future.index[-1], "mid_c"] = Decimal("9")
    early = build_research_frame({"EUR_USD": primary, "GBP_USD": aux}, required_instruments=("EUR_USD",), include_smt=False)
    changed = build_research_frame({"EUR_USD": primary, "GBP_USD": future}, required_instruments=("EUR_USD",), include_smt=False)
    assert np.allclose(early["gu_mid"].iloc[:-1].to_numpy(dtype=float), changed["gu_mid"].iloc[:-1].to_numpy(dtype=float))

    h1 = _frame_from_prices(
        [datetime(2019, 6, 3, 9, 0, tzinfo=UTC), datetime(2019, 6, 3, 10, 0, tzinfo=UTC)],
        ["1.2000", "1.3000"],
        "EUR_USD",
    )
    h1["close_time"] = [datetime(2019, 6, 3, 10, 0, tzinfo=UTC), datetime(2019, 6, 3, 11, 0, tzinfo=UTC)]
    h1["granularity"] = "H1"
    m1_times = [datetime(2019, 6, 3, 10, 58, tzinfo=UTC), datetime(2019, 6, 3, 11, 0, tzinfo=UTC)]
    m1 = _frame_from_prices(m1_times, ["1.1000", "1.1001"])
    # decision time is the M1 close, one minute after open
    joined = build_research_frame({"EUR_USD": m1}, higher={("EUR_USD", "H1"): h1}, freshness=timedelta(hours=3))
    before = joined.iloc[0]["htf_EUR_USD_H1_ret"]
    after = joined.iloc[1]["htf_EUR_USD_H1_ret"]
    assert pd.isna(before)
    assert pd.notna(after)

    only = build_research_frame({"EUR_USD": primary}, required_instruments=("EUR_USD",))
    assert not only["abstain"].all()
    missing = build_research_frame({"EUR_USD": primary}, required_instruments=("EUR_USD", "GBP_USD"))
    assert missing["abstain"].all()

    window = build_windows(np.arange(6), 3)
    altered = np.arange(6, dtype=float)
    altered[-1] = 99
    other = build_windows(altered, 3)
    assert np.allclose(window[3], other[3])


def test_labels_do_not_cross_the_fold():
    decision = datetime(2023, 12, 31, 22, 0, tzinfo=UTC)
    label_end = datetime(2024, 1, 2, tzinfo=UTC)
    assert purge_mask([decision], [label_end], datetime(2023, 12, 31, 23, 59, 59, tzinfo=UTC)) == [False]
    inside = purge_mask(
        [datetime(2023, 6, 1, tzinfo=UTC)],
        [datetime(2023, 6, 2, tzinfo=UTC)],
        datetime(2023, 12, 31, 23, 59, 59, tzinfo=UTC),
    )
    assert inside == [True]
    with pytest.raises(LeakageError):
        assert_discovery_frame(pd.DataFrame({"close_time": [VALIDATION_START]}))


def test_qualification_selector_and_calendar():
    # V1.3: a fold carries its eligible-month returns and the M1 stop check must have run.
    # V1.4: it also carries the closed trades of every test year.
    good = [
        FoldMetrics("a", True, None, 0.02, 21, {2017, 2018}, net_return_1_5x=0.004, eligible_returns=[0.01, 0.01], trades_by_year={2017: 11, 2018: 10}),
        FoldMetrics("b", True, None, 0.03, 25, {2019, 2020}, net_return_1_5x=0.004, eligible_returns=[0.02, 0.02], trades_by_year={2019: 12, 2020: 13}),
        FoldMetrics("c", True, None, 0.01, 30, {2021, 2022, 2023}, net_return_1_5x=0.004, eligible_returns=[0.015, 0.015, 0.015], trades_by_year={2021: 10, 2022: 10, 2023: 10}),
    ]
    passed = assess_folds(good, m1_unresolved=0)
    assert passed.qualified and passed.selection_score is not None
    assert passed.selection_score == passed.score
    thin = [FoldMetrics("a", True, None, 0.01, 5, {2019}, net_return_1_5x=0.01, eligible_returns=[0.02, 0.02], trades_by_year={2019: 5})]
    failed = assess_folds(thin, m1_unresolved=0)
    assert not failed.qualified
    assert failed.selection_score is None
    # Too few trades is no evidence. It has no score; it is not a zero.
    assert failed.score is None
    assert failed.status == "INSUFFICIENT_EVIDENCE"

    from atlas.validation.selector import select_candidate, resolve_conflicts
    from atlas.atlas_core.interfaces import OrderIntent

    choice = select_candidate([
        {"qualified": True, "selection_score": 0.2, "max_drawdown": 0.05, "strategy_id": "b"},
        {"qualified": True, "selection_score": 0.2, "max_drawdown": 0.04, "strategy_id": "a"},
        {"qualified": False, "selection_score": 0.9, "max_drawdown": 0.01, "strategy_id": "c"},
    ])
    assert choice.strategy_id == "a"
    assert select_candidate([]).status == "NO_QUALIFIED_MODEL"
    when = datetime(2019, 1, 2, tzinfo=UTC)
    resolved = resolve_conflicts([
        OrderIntent(when, "EUR_USD", 1, Decimal("0.001"), Decimal("0.001"), timedelta(minutes=5), "a", "m", "M1"),
        OrderIntent(when, "EUR_USD", -1, Decimal("0.001"), Decimal("0.001"), timedelta(minutes=5), "b", "m", "M1"),
    ])
    assert resolved[0].direction == 0

    from atlas.local_research.dsl import SpecError, compile_intents, validate_params
    with pytest.raises(SpecError):
        validate_params("momentum", {"lookback": 5, "threshold_pips": 1}, calendar={"month": 1, "weekday": 0})
    closes = np.linspace(1.1, 1.2, 8)
    times = [datetime(2019, 1, 2, 15, i, tzinfo=UTC) for i in range(8)]
    january = compile_intents("momentum", {"lookback": 2, "threshold_pips": 0}, closes, times, calendar={"month": 1})
    february_times = [datetime(2019, 2, 4, 15, i, tzinfo=UTC) for i in range(8)]
    february = compile_intents("momentum", {"lookback": 2, "threshold_pips": 0}, closes, february_times, calendar={"month": 1})
    assert january and february == []
    hurdle_small = expected_max_sharpe(1)
    hurdle_large = expected_max_sharpe(100)
    assert hurdle_large > hurdle_small


def test_local_ledger_ollama_and_search(tmp_path):
    from atlas.local_research.ledger import IncompatibleResume, Ledger
    from atlas.local_research.ollama import ApprovalRequired, MaliciousProposal, analyst_interval, propose, run_untrusted_code, validate_proposal
    from atlas.local_research.search import run_search

    ledger = Ledger(tmp_path / "a.sqlite", evaluator_version="1.1.0", config_hash="c", data_hash="d", seed=3)
    ledger.start("h1", "momentum", {"lookback": 2}, None, "general", 3)
    ledger.complete("h1", {"geometric_monthly": 0.0, "qualified": False, "selection_score": None}, 0.1)
    assert ledger.has("h1")
    ledger.close()
    again = Ledger(tmp_path / "a.sqlite", evaluator_version="1.1.0", config_hash="c", data_hash="d", seed=3)
    assert again.counts()["COMPLETE"] == 1
    again.close()
    with pytest.raises(IncompatibleResume):
        Ledger(tmp_path / "a.sqlite", evaluator_version="1.0.0", config_hash="c", data_hash="d", seed=3)

    stale = Ledger(tmp_path / "b.sqlite", evaluator_version="1.1.0", config_hash="c", data_hash="d", seed=3)
    stale.start("run", "momentum", {"lookback": 2}, None, "general", 3)
    stale.conn.execute("UPDATE trials SET heartbeat_utc=? WHERE candidate_hash='run'", ("2000-01-01T00:00:00+00:00",))
    assert stale.recover_stale(timedelta(seconds=10)) == 1
    stale.close()

    with pytest.raises(MaliciousProposal):
        validate_proposal({"action": "run_shell", "cmd": "curl", "rationale": "x"})
    with pytest.raises(MaliciousProposal):
        validate_proposal({"action": "propose_strategy", "family": "momentum", "timeframe": "M1", "params": {"lookback": 2, "threshold_pips": 1}, "code": "import os", "rationale": "no"})
    with pytest.raises(MaliciousProposal):
        validate_proposal({"action": "propose_strategy", "family": "momentum", "timeframe": "M1", "params": {"lookback": 4, "threshold_pips": 1}, "calendar": {}, "direction_mode": "long_short", "rationale": "M1 research is not allowed"})
    good = validate_proposal({"action": "propose_strategy", "family": "momentum", "timeframe": "M5", "params": {"lookback": 4, "threshold_pips": 1}, "calendar": {}, "direction_mode": "long_short", "rationale": "try a short lookback"})
    assert good["family"] == "momentum"
    assert propose({"completed": 3}, lambda _prompt: (_ for _ in ()).throw(ConnectionError("down"))) == []
    assert analyst_interval(5, 20) == 10
    assert analyst_interval(50, 0) == 40
    with pytest.raises(ApprovalRequired):
        run_untrusted_code("print(1)")

    start = datetime(2019, 3, 4, 12, 0, tzinfo=UTC)
    times = [start + timedelta(minutes=i) for i in range(40)]
    prices = [Decimal("1.1000") + Decimal(i) * Decimal("0.0001") for i in range(40)]
    tape = _frame_from_prices(times, [str(p) for p in prices])
    # Execution tape uses open_time; decisions are the close of each bar, which equals the next open.
    search_ledger = Ledger(tmp_path / "search.sqlite", evaluator_version="1.1.0", config_hash="c", data_hash="d", seed=1)
    summary = run_search(prices, [t + timedelta(minutes=1) for t in times], tape, search_ledger, n_trials=4, seed=1)
    assert summary["completed"]["COMPLETE"] >= 1
    first = search_ledger.completed_hashes()
    run_search(prices, [t + timedelta(minutes=1) for t in times], tape, search_ledger, n_trials=4, seed=1)
    assert search_ledger.completed_hashes() == first
    search_ledger.close()


def test_models_adapter_ablation_and_checkpoint(tmp_path):
    from atlas.ml_research.experiment import TrainOnlyScaler, calibrate_threshold, load_checkpoint, run_ablations, save_checkpoint
    from atlas.ml_research.models.linear import LabelShapeError, RidgeModel
    from atlas.ml_research.models.sequences import ALSTM, CompactTFT, TCN, assert_no_future_market_input, fit_sequence
    from atlas.ml_research.models.trees import CatBoostModel, LightGBMModel, XGBoostModel
    from atlas.ml_research.qlib_adapter import AlignmentError, EquityAssumptionError, align_fx_label, qlib_runtime_status, reject_equity_spec
    import torch

    x = np.array([[1.0], [2.0], [3.0]])
    y = np.array([2.0, 4.0, 6.0])
    ridge = RidgeModel(lam=0).fit(x, y)
    assert ridge.predict([[4.0]])[0] == pytest.approx(8.0, abs=1e-6)
    with pytest.raises(LabelShapeError):
        ridge.fit(x, np.ones((3, 2)))
    ridge.export(tmp_path / "ridge.json")
    assert RidgeModel.load(tmp_path / "ridge.json").predict([[4.0]])[0] == pytest.approx(8.0, abs=1e-6)

    rng = np.random.default_rng(0)
    features = rng.normal(size=(40, 3))
    target = features[:, 0] * 0.5 + rng.normal(scale=0.01, size=40)
    for cls in (LightGBMModel, XGBoostModel, CatBoostModel):
        model = cls(seed=0, n_estimators=15) if cls is not CatBoostModel else cls(seed=0, iterations=15)
        model.fit(features, target)
        pred = model.predict(features[:5])
        assert pred.shape == (5,)
        assert np.isfinite(pred).all()

    from atlas.ml_research.models.double_ensemble import DoubleEnsemble
    ensemble = DoubleEnsemble(num_models=2, epochs=8, bins_fs=3, bins_sr=4, seed=0).fit(features, target)
    assert np.isfinite(ensemble.predict(features[:4])).all()

    series = rng.normal(size=(6, 10, 3)).astype(np.float32)
    labels = series[:, -1, 0]
    tcn = fit_sequence(TCN(3, channels=4), series, labels, epochs=1, seed=1)
    left = tcn.forward_sequence(torch.tensor(series)).detach()
    changed = series.copy()
    changed[:, 8:, :] += 3
    right = tcn.forward_sequence(torch.tensor(changed)).detach()
    assert torch.allclose(left[:, :8], right[:, :8], atol=1e-5)
    alstm = ALSTM(3, hidden=4)
    alstm.eval()
    with torch.no_grad():
        a = alstm.forward_sequence(torch.tensor(series))
        b = alstm.forward_sequence(torch.tensor(changed))
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-5)
    tft = CompactTFT(3, 2, width=4, horizon=2)
    assert_no_future_market_input(tft)
    calendar = torch.zeros(6, 2, 2)
    with torch.no_grad():
        out = tft.median(torch.tensor(series[:, :, :]), calendar) if False else tft.median(torch.tensor(series), calendar)
    assert out.shape[0] == 6

    status = qlib_runtime_status()
    assert status["adopted"] is False
    with pytest.raises(EquityAssumptionError):
        reject_equity_spec({"dataset": "Alpha158", "cross_sectional_rank": True})
    index = pd.DatetimeIndex([datetime(2019, 1, 2, tzinfo=UTC)])
    aligned = align_fx_label(pd.Series([0.1], index=index), index)
    assert aligned[0] == pytest.approx(0.1)
    with pytest.raises(AlignmentError):
        align_fx_label(pd.Series([0.1], index=index + pd.Timedelta(days=1)), index)
    with pytest.raises(EquityAssumptionError):
        align_fx_label(pd.Series([0.1], index=pd.MultiIndex.from_tuples([("EUR_USD", index[0])])), index)

    scaler = TrainOnlyScaler().fit(np.array([[0.0], [2.0]]))
    assert scaler.mean_[0] == pytest.approx(1.0)
    assert calibrate_threshold.__code__.co_varnames[:2] == ("pred_train", "outcome_train")
    state = {"completed": [1], "next_index": 2}
    save_checkpoint(tmp_path / "ckpt.json", state)
    assert load_checkpoint(tmp_path / "ckpt.json")["next_index"] == 2
    (tmp_path / "ckpt.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "ckpt.json")

    start = datetime(2019, 6, 3, 10, 0, tzinfo=UTC)
    times = [start + timedelta(minutes=i) for i in range(10)]
    eu = _frame_from_prices(times, ["1.1000"] * 10)
    gu = _frame_from_prices(times, ["1.2500"] * 10, "GBP_USD")
    eg = _frame_from_prices(times, ["0.8800"] * 10, "EUR_GBP")
    report = run_ablations(
        {"EUR_USD": eu, "GBP_USD": gu, "EUR_GBP": eg},
        build_research_frame,
        lambda name, rows, budget, capacity: {"name": name, "rows": rows, "budget": budget},
        budget=2,
        capacity=1,
        folds=3,
    )
    budgets = {item["budget"] for item in report["ablations"].values()}
    assert budgets == {2}
    assert report["ablations"]["A"]["full_history_rows"] >= report["ablations"]["A"]["matched_rows"]
    with pytest.raises(Exception):
        run_ablations({"EUR_USD": eu}, build_research_frame, lambda *a, **k: {}, budget=0, capacity=1, folds=1)


def test_security_cli_and_shared_evaluator(tmp_path, monkeypatch):
    assert "secret-token" not in redact("Authorization: Bearer secret-token", ["secret-token"])
    with pytest.raises(ArtifactError):
        resolve_under(tmp_path, "../outside.txt")
    from atlas.deployment.interface import place_order
    with pytest.raises(NotImplementedError):
        place_order("EUR_USD", 1)
    for path in (ROOT / "atlas").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and "Regime" in node.name:
                raise AssertionError(path.name)

    import atlas.atlas_core.labels as labels
    import atlas.local_research.search as search
    assert labels.simulate is search.simulate

    from atlas.cli import main
    monkeypatch.setattr("atlas.cli.load_project_env", lambda: None)
    monkeypatch.delenv("OANDA_API_TOKEN", raising=False)
    assert main(["data", "probe"]) == 2
    monkeypatch.setattr("atlas.cli.FOUNDATION", tmp_path / "no_foundation.json")
    assert main(["research", "local", "--resume", "--data", str(tmp_path / "2024")]) == 3
    from atlas.atlas_core.version import SPEC_VERSION

    (tmp_path / "stale_foundation.json").write_text(json.dumps({"exit_code": 0, "spec_version": "1.1"}), encoding="utf-8")
    monkeypatch.setattr("atlas.cli.FOUNDATION", tmp_path / "stale_foundation.json")
    # A pass recorded under an earlier spec version does not unlock research.
    assert main(["research", "local", "--resume", "--data", str(tmp_path / "2024")]) == 3
    (tmp_path / "foundation.json").write_text(json.dumps({"exit_code": 0, "spec_version": SPEC_VERSION}), encoding="utf-8")
    monkeypatch.setattr("atlas.cli.FOUNDATION", tmp_path / "foundation.json")
    assert main(["research", "local", "--resume", "--data", str(tmp_path / "2024")]) == 2
    receipt = tmp_path / "receipt.json"
    assert main(["validate", "--year", "2024", "--frozen-manifest", "m", "--receipt", str(receipt)]) == 0
    assert main(["validate", "--year", "2024", "--frozen-manifest", "m", "--receipt", str(receipt)]) == 2
    assert main(["validate", "--year", "2025", "--frozen-manifest", "m", "--receipt", str(tmp_path / "other.json")]) == 2
    hold_root = tmp_path / "hold"
    hold_root.mkdir()
    (hold_root / "manifest.json").write_text(json.dumps({"schema_version": "1.1", "frozen": True, "partitions": [], "instruments": {}}), encoding="utf-8")
    assert main(["holdout", "--frozen-manifest", "m", "--root", str(hold_root), "--receipt", str(tmp_path / "h.json"), "--access-log", str(tmp_path / "access.jsonl")]) == 2
    assert main(["holdout", "--frozen-manifest", "m", "--explicit-unlock", "--root", str(hold_root), "--receipt", str(tmp_path / "h.json"), "--access-log", str(tmp_path / "access.jsonl")]) == 0
    assert "holdout" in (tmp_path / "access.jsonl").read_text(encoding="utf-8")

    months = monthly_returns(
        [datetime(2019, 1, 31, tzinfo=UTC), datetime(2019, 3, 31, tzinfo=UTC)],
        [Decimal("10000"), Decimal("10000")],
        Decimal("10000"),
    )
    assert [row["month"] for row in months] == [1, 2, 3]
    assert all(row["return"] == 0 for row in months)
    assert content_hash({"a": 1}) == content_hash({"a": 1})
    assert content_hash({"a": 1}) != content_hash({"a": 2})


def test_three_instrument_download_and_aggregation(tmp_path):
    from atlas.data.aggregate import aggregate, reconcile
    from atlas.data.download import download_instruments

    class Stub:
        def get_candles(self, instrument, params):
            if instrument == "GBP_USD":
                raise TimeoutError("auxiliary source failed")
            # The pager asks again with includeFirst=false. The endpoint then
            # leaves out the boundary candle, so this one-candle history is over.
            candles = [] if params.get("includeFirst") == "false" else [_api_candle("2020-01-06T15:00:00.000000000Z")]
            return {
                "instrument": instrument,
                "granularity": params["granularity"],
                "candles": candles,
            }

    result = download_instruments(
        Stub(),
        tmp_path / "snap",
        ["EUR_USD", "GBP_USD", "EUR_GBP"],
        ["M1"],
        _dt("2020-01-06T15:00:00"),
        _dt("2020-01-06T16:00:00"),
        page_limit=10,
    )
    assert set(result["errors"]) == {"GBP_USD:M1"}
    assert result["errors"]["GBP_USD:M1"].startswith("TimeoutError")
    stored = list((tmp_path / "snap" / "parquet").rglob("*.parquet"))
    assert {path.parts[-5] for path in stored} == {"EUR_USD", "EUR_GBP"}

    start = datetime(2020, 1, 6, 15, 0, tzinfo=UTC)
    rows = []
    for i, price in enumerate(["1.10000", "1.10020", "1.10010"]):
        candle = _api_candle((start + timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%S.000000000Z"), price, "1.10030")
        rows.append(candle)
    parsed = parse_candle_page({"instrument": "EUR_USD", "granularity": "M1", "candles": rows})
    clean, bad, _report = validate_frame(parsed)
    assert bad.empty
    grouped = aggregate(clean, "H1")
    assert len(grouped) == 1
    assert Decimal(str(grouped["bid_h"].iloc[0])) == Decimal("1.10020")
    assert Decimal(str(grouped["bid_l"].iloc[0])) == Decimal("1.10000")
    native = grouped.copy()
    native["bid_c"] = ["1.10011"]
    report = reconcile(native, grouped)
    assert report["mismatches"] == 1
    assert report["policy"] == "native"


def test_reference_numba_parity_and_identical_intents():
    rng = random.Random(4)
    start = datetime(2019, 4, 2, 12, 0, tzinfo=UTC)
    rows = []
    price = Decimal("1.1200")
    for i in range(80):
        price += Decimal(rng.choice(["-0.0001", "0", "0.0001"]))
        rows.append({
            "open_time": start + timedelta(minutes=i),
            "close_time": start + timedelta(minutes=i + 1),
            "bid_o": price, "bid_h": price + Decimal("0.0003"), "bid_l": price - Decimal("0.0003"), "bid_c": price,
            "ask_o": price + Decimal("0.0002"), "ask_h": price + Decimal("0.0005"), "ask_l": price - Decimal("0.0001"), "ask_c": price + Decimal("0.0002"),
            "complete": True,
        })
    tape = pd.DataFrame(rows)
    from atlas.atlas_core.interfaces import OrderIntent
    intents = []
    for i in range(8):
        when = start + timedelta(minutes=5 + i * 6)
        intents.append(OrderIntent(when, "EUR_USD", 1 if i % 2 == 0 else -1, Decimal("0.002"), Decimal("0.003"), timedelta(minutes=4), f"s{i}", "m", "M1"))
    cfg = SimConfig(slippage_pips=Decimal("0"), adverse_cost_pips=Decimal("0"), financing_long_annual=Decimal("0"), financing_short_annual=Decimal("0"))
    left = simulate(tape, intents, cfg, engine="reference")
    right = simulate(tape, intents, cfg, engine="numba")
    assert [trade.pnl for trade in left.trades] == [trade.pnl for trade in right.trades]
    assert left.realized_equity == right.realized_equity
    assert [item.reason for item in left.rejections] == [item.reason for item in right.rejections]
