from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from atlas.ml_research.colab_io import iter_discovery_sources, prepare_discovery_cache, publish_tree, verify_hash
from atlas.ml_research.runner import executable_returns, run_ml_from_tape


def _tape(start, count):
    rows = []
    price = 1.1
    rng = np.random.default_rng(1)
    for i in range(count):
        price = max(1.0, price + float(rng.normal(0, 0.0002)))
        bid = Decimal(str(round(price, 5)))
        ask = bid + Decimal("0.0002")
        stamp = start + timedelta(minutes=5 * i)
        rows.append({
            "open_time": stamp,
            "close_time": stamp + timedelta(minutes=5),
            "bid_o": float(bid), "bid_h": float(bid + Decimal("0.0003")), "bid_l": float(bid - Decimal("0.0003")), "bid_c": float(bid),
            "ask_o": float(ask), "ask_h": float(ask + Decimal("0.0003")), "ask_l": float(ask - Decimal("0.0003")), "ask_c": float(ask),
        })
    return pd.DataFrame(rows)


def test_cache_skips_m1_and_later_years(tmp_path):
    source = tmp_path / "src"
    for relative in (
        "EUR_USD/M5/2023/01/candles.parquet",
        "EUR_USD/M5/2024/01/candles.parquet",
        "EUR_USD/M1/2023/01/candles.parquet",
        "GBP_USD/H1/2022/06/candles.parquet",
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"parquet-bytes")
    copied = list(iter_discovery_sources(source))
    assert all("2024" not in path.parts and "M1" not in path.parts for path in copied)
    info = prepare_discovery_cache(source, tmp_path / "ssd")
    assert info["files"] == 2
    assert verify_hash(tmp_path / "ssd") == info["hash"]


def test_publish_writes_checksums(tmp_path):
    source = tmp_path / "ml"
    source.mkdir()
    (source / "report.json").write_text("{}", encoding="utf-8")
    published = publish_tree(source, tmp_path / "drive")
    assert published["files"] == 1
    assert (tmp_path / "drive" / "report.json.sha256").exists()


def test_ml_runner_rejects_2024_and_finishes_a_small_tape(tmp_path):
    start = datetime(2016, 6, 1, tzinfo=timezone.utc)
    early = _tape(start, 400)
    later = _tape(datetime(2017, 3, 1, tzinfo=timezone.utc), 400)
    tape = pd.concat([early, later], ignore_index=True)
    long_r, short_r = executable_returns(tape)
    assert np.isfinite(long_r[:100]).all()
    assert np.isfinite(short_r[:100]).all()
    report = run_ml_from_tape(tape, tmp_path / "out", minutes=2, resume=False)
    assert report["warning"]
    assert (tmp_path / "out" / "state.json").exists()
    again = run_ml_from_tape(tape, tmp_path / "out", minutes=2, resume=True)
    assert again["hypotheses"] == 0
    leaked = tape.copy()
    leaked.loc[0, "close_time"] = datetime(2024, 1, 2, tzinfo=timezone.utc)
    try:
        run_ml_from_tape(leaked, tmp_path / "bad", minutes=1, resume=False)
        raised = False
    except ValueError:
        raised = True
    assert raised
