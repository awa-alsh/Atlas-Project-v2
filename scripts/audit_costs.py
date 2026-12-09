"""Transaction cost audit (UPGRADE.md section 12, Phase 1).

Read-only. Candles are opened through the discovery loaders, so nothing from
2024 on is read, and M1 is not read at all. Every P&L number comes from
`atlas.execution.simulate`; this script only takes apart what the simulator
charged. It changes no rule and no cost assumption.

Three parts:

A. Quoted spread at the M5 bar open, by pair, year, UTC hour and weekday.
B. Probe trades through the simulator: one order per weekday at a fixed UTC
   hour, a stop too far away to be reached and no target, so every exit is a
   time exit and the cost of a round trip splits exactly into half the spread
   at entry, half the spread at exit, slippage and financing. The identity
   gross mid move - spread - slippage - financing = simulator P&L per unit
   is checked on every trade. If spread were charged twice it would not hold.
C. The prediction model's stored signals (research/models), run with all costs
   and with none, to reproduce the "2.4 to 3.0 pips" recorded in
   docs/DECISIONS.md and say what it is made of.

Financing is charged from the dated schedule of spec V2.0.4 by default and
written to cost_audit_v20.json. `--financing proxy` charges the constant 6%
and 2% of V1.1 to V1.5 instead, which is what the Phase 1 audit of 9 December
2026 measured (cost_audit.json, kept as written). Only EUR_USD is simulated
(V2.0.2); the spread of the support pairs is still reported.

Run from the repository root:

    .venv\\Scripts\\python.exe scripts\\audit_costs.py --data data/snapshot
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.atlas_core.interfaces import OrderIntent  # noqa: E402
from atlas.atlas_core.policy import DISCOVERY_CONFIG  # noqa: E402
from atlas.atlas_core.timealign import ns  # noqa: E402
from atlas.execution import prepare_tape, simulate  # noqa: E402
from atlas.local_research.discovery import load_discovery_tape  # noqa: E402

UTC = timezone.utc
PIP = 1e-4
TICK = 1e-8
START = datetime(2011, 1, 1, tzinfo=UTC)
END = datetime(2023, 12, 29, 23, 59, 59, tzinfo=UTC)
PROBE_HOLDS = (60, 240, 480, 1440, 2880, 5760, 7200, 14400)  # minutes: 1h to 10 days
PROBE_STOP = Decimal("0.1")  # 1,000 pips: never reached, so every exit is a time exit
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def load_m5(parquet_root: Path, instrument: str) -> pd.DataFrame:
    frame = load_discovery_tape(parquet_root, instrument, "M5", start_year=START.year)
    frame = frame[(frame["open_time"] >= pd.Timestamp(START)) & (frame["open_time"] <= pd.Timestamp(END))]
    return frame.reset_index(drop=True)


# ----- A. quoted spread ------------------------------------------------------


def _stats(values: pd.Series) -> dict:
    return {
        "bars": int(values.size),
        "median": round(float(values.median()), 3),
        "mean": round(float(values.mean()), 3),
        "p90": round(float(values.quantile(0.9)), 3),
    }


def spread_profile(frame: pd.DataFrame) -> dict:
    """Quoted spread at the bar open, in pips. The open is where the simulator fills entries and time exits."""
    spread = (frame["ask_o"] - frame["bid_o"]) / PIP
    stamps = pd.to_datetime(frame["open_time"], utc=True)
    return {
        "all": _stats(spread),
        "by_year": {str(key): _stats(part) for key, part in spread.groupby(stamps.dt.year)},
        "by_utc_hour": {f"{int(key):02d}": _stats(part) for key, part in spread.groupby(stamps.dt.hour)},
        "by_weekday": {WEEKDAYS[int(key)]: _stats(part) for key, part in spread.groupby(stamps.dt.day_of_week)},
    }


# ----- B. probe trades through the simulator ---------------------------------


def probe_decisions(open_ns: np.ndarray, hour: int) -> list:
    """One decision per weekday at `hour`:00 UTC, kept only where an M5 bar opens at that instant."""
    days = pd.bdate_range(START.date(), (END - timedelta(days=21)).date(), tz="UTC")
    stamps = [(day + pd.Timedelta(hours=hour)).to_pydatetime() for day in days]
    wanted = np.asarray([ns(stamp) for stamp in stamps], dtype=np.int64)
    at = np.searchsorted(open_ns, wanted)
    present = (at < len(open_ns)) & (open_ns[np.minimum(at, len(open_ns) - 1)] == wanted)
    return [stamp for stamp, keep in zip(stamps, present.tolist()) if keep]


def decompose(result, tape, config) -> pd.DataFrame:
    """Per trade, in pips per unit: gross mid move, half spread at entry and exit, slippage, financing, net."""
    trades = result.trades
    count = len(trades)
    if count == 0:
        return pd.DataFrame()
    direction = np.fromiter((trade.direction for trade in trades), dtype=np.float64, count=count)
    units = np.fromiter((trade.units for trade in trades), dtype=np.float64, count=count)
    entry_ns = np.fromiter((ns(trade.entry_time) for trade in trades), dtype=np.int64, count=count)
    exit_ns = np.fromiter((ns(trade.exit_time) for trade in trades), dtype=np.int64, count=count)
    entry_price = np.fromiter((float(trade.entry_price) for trade in trades), dtype=np.float64, count=count)
    exit_price = np.fromiter((float(trade.exit_price) for trade in trades), dtype=np.float64, count=count)
    pnl = np.fromiter((float(trade.pnl) for trade in trades), dtype=np.float64, count=count)
    financing = np.fromiter((float(trade.financing) for trade in trades), dtype=np.float64, count=count)
    timed = np.fromiter((trade.exit_reason == "time" for trade in trades), dtype=bool, count=count)
    entry_bar = np.searchsorted(tape.open_ns, entry_ns)
    exit_bar = np.searchsorted(tape.open_ns, exit_ns)
    bid_e, ask_e = tape.bid_o[entry_bar] * TICK, tape.ask_o[entry_bar] * TICK
    bid_x, ask_x = tape.bid_o[exit_bar] * TICK, tape.ask_o[exit_bar] * TICK
    slip = float(config.slippage_pips) * float(config.pip_size)
    # What the kernel's rules say the fills should be: buy the ask and sell the bid, slippage against the trade.
    expected_entry = np.where(direction > 0, ask_e + slip, bid_e - slip)
    expected_exit = np.where(direction > 0, bid_x - slip, ask_x + slip)
    gross = direction * ((bid_x + ask_x) / 2 - (bid_e + ask_e) / 2)
    half_entry = (ask_e - bid_e) / 2
    half_exit = (ask_x - bid_x) / 2
    net = pnl / units
    fin = financing / units
    frame = pd.DataFrame(
        {
            "direction": direction.astype(int),
            "weekday": pd.to_datetime(entry_ns, utc=True).day_of_week,
            "timed": timed,
            "gross": gross / PIP,
            "half_entry": half_entry / PIP,
            "half_exit": half_exit / PIP,
            "slippage": np.full(count, 2 * slip / PIP),
            "financing": fin / PIP,
            "net": net / PIP,
            "entry_mismatch": np.abs(entry_price - expected_entry) / PIP,
            "exit_mismatch": np.where(timed, np.abs(exit_price - expected_exit) / PIP, 0.0),
        }
    )
    frame["cost"] = frame["half_entry"] + frame["half_exit"] + frame["slippage"] + frame["financing"]
    # Zero when the simulator charged the spread once, the slippage twice (once per fill) and the financing as booked.
    frame["residual"] = np.where(timed, frame["gross"] - frame["cost"] - frame["net"], 0.0)
    return frame


def run_probes(tape, instrument: str, hours, say) -> tuple:
    rows = []
    worst = {"residual_pips": 0.0, "entry_mismatch_pips": 0.0, "exit_mismatch_pips": 0.0, "non_time_exits": 0, "trades": 0}
    for hold in PROBE_HOLDS:
        started = time.perf_counter()
        for hour in hours:
            decisions = probe_decisions(tape.open_ns, hour)
            for direction in (1, -1):
                intents = [
                    OrderIntent(
                        decision_time=stamp,
                        instrument=instrument,
                        direction=direction,
                        stop_distance=PROBE_STOP,
                        target_distance=None,
                        max_holding=timedelta(minutes=hold),
                        strategy_id="cost-probe",
                        model_id="cost-probe",
                        timeframe="M5",
                    )
                    for stamp in decisions
                ]
                result = simulate(tape, intents, DISCOVERY_CONFIG, engine="numba", instrument=instrument)
                frame = decompose(result, tape, DISCOVERY_CONFIG)
                if frame.empty:
                    continue
                worst["trades"] += len(frame)
                worst["non_time_exits"] += int((~frame["timed"]).sum())
                worst["residual_pips"] = max(worst["residual_pips"], float(frame["residual"].abs().max()))
                worst["entry_mismatch_pips"] = max(worst["entry_mismatch_pips"], float(frame["entry_mismatch"].max()))
                worst["exit_mismatch_pips"] = max(worst["exit_mismatch_pips"], float(frame["exit_mismatch"].max()))
                frame = frame[frame["timed"]]
                for weekday, part in frame.groupby("weekday"):
                    rows.append(
                        {
                            "instrument": instrument,
                            "hold": hold,
                            "hour": hour,
                            "direction": direction,
                            "weekday": int(weekday),
                            "n": len(part),
                            **{name: float(part[name].sum()) for name in ("gross", "half_entry", "half_exit", "slippage", "financing", "cost", "net")},
                            "financed": int((part["financing"] > 0).sum()),
                        }
                    )
        say(f"  {instrument} hold {hold:>5}m: {time.perf_counter() - started:.0f}s")
    return pd.DataFrame(rows), worst


def _means(table: pd.DataFrame, by) -> dict:
    """Average cost of a round trip per group. Costs only.

    The probes' price moves are used for the identity check and are not written
    out: a table of average moves by hour and hold would be a search for clock
    effects that no experiment count had recorded.
    """
    grouped = table.groupby(by)[["n", "half_entry", "half_exit", "slippage", "financing", "cost", "financed"]].sum()
    out = {}
    for key, row in grouped.iterrows():
        label = "|".join(str(part) for part in key) if isinstance(key, tuple) else str(key)
        n = row["n"]
        out[label] = {
            "trades": int(n),
            "spread": round((row["half_entry"] + row["half_exit"]) / n, 3),
            "slippage": round(row["slippage"] / n, 3),
            "financing": round(row["financing"] / n, 3),
            "total_cost": round(row["cost"] / n, 3),
            "share_financed": round(row["financed"] / n, 3),
        }
    return out


def probe_summary(table: pd.DataFrame) -> dict:
    side = table.assign(side=np.where(table["direction"] > 0, "long", "short"))
    day = table.assign(day=[WEEKDAYS[value] for value in table["weekday"]])
    return {
        "by_hold": _means(table, "hold"),
        "by_hold_and_side": _means(side, ["hold", "side"]),
        "by_hold_and_entry_hour": _means(table, ["hold", "hour"]),
        "by_hold_and_entry_weekday": _means(day, ["hold", "day"]),
    }


def stress_check(tape, instrument: str) -> dict:
    """One probe at 1.5x costs: the spread, the slippage and the financing should each be 1.5 times the base."""
    from atlas.local_research.screen import STRESS_FACTOR, widen_tape

    decisions = probe_decisions(tape.open_ns, 12)
    out = {}
    for label, used_tape, config in (
        ("base", tape, DISCOVERY_CONFIG),
        ("stress_1_5x", widen_tape(tape, STRESS_FACTOR), replace(DISCOVERY_CONFIG, cost_multiplier=STRESS_FACTOR)),
    ):
        if used_tape is None:
            out[label] = None
            continue
        intents = [
            OrderIntent(stamp, instrument, 1, PROBE_STOP, None, timedelta(minutes=1440), "cost-probe", "cost-probe", "M5")
            for stamp in decisions
        ]
        result = simulate(used_tape, intents, config, engine="numba", instrument=instrument)
        frame = decompose(result, used_tape, replace(config, slippage_pips=config.slippage_pips * config.cost_multiplier))
        frame = frame[frame["timed"]]
        out[label] = {
            "trades": len(frame),
            "spread": round(float((frame["half_entry"] + frame["half_exit"]).mean()), 4),
            "slippage": round(float(frame["slippage"].mean()), 4),
            "financing": round(float(frame["financing"].mean()), 4),
            "total_cost": round(float(frame["cost"].mean()), 4),
            "max_abs_residual": float(frame["residual"].abs().max()),
        }
    return out


# ----- C. the prediction model's recorded cost -------------------------------


def model_costs(parquet_root: Path, models_dir: Path, instrument: str, timeframe: str, say, proxy: bool = False) -> list:
    """Each stored model variant with all costs and with none, and what the difference is made of.

    `proxy` charges the constant financing rates of V1.1 to V1.5 in place of the schedule of V2.0.4.
    """
    from atlas.local_research.evaluate import DiscoveryContext
    from atlas.local_research.report import mid_quotes
    from atlas.local_research.screen import SCREEN_FOLDS
    from atlas.ml_research.predictor import LABELS, attach_predictions, model_candidates, predictions_path

    path = predictions_path(models_dir, instrument, timeframe)
    if not path.exists():
        say(f"  no stored predictions for {instrument} {timeframe}; skipped")
        return []
    # The M1 stop check is not needed to measure costs, so M1 is not loaded.
    context = DiscoveryContext.from_snapshot(parquet_root, timeframes=(timeframe,), folds=SCREEN_FOLDS, instrument=instrument, with_m1=False)
    if proxy:
        context = context.variant(drop_financing=True)
    attach_predictions(context, timeframe, pd.read_parquet(path))
    free = replace(context.config, slippage_pips=Decimal("0"), financing_long_annual=Decimal("0"), financing_short_annual=Decimal("0"))
    at_mid = context.variant(config=free, transform=mid_quotes, drop_financing=True)
    tapes = {fold.fold_id: tape for fold, tape in zip(context.folds, context.execution_tapes)}
    slip = float(context.config.slippage_pips)
    rows = []
    for candidate in model_candidates(instrument, timeframe):
        number = candidate["params"]["model"]
        if number not in (0, 1):
            continue  # the recorded figure is for the two short labels
        net = context.evaluate(candidate, keep_trades=True)
        gross = at_mid.evaluate(candidate, keep_trades=True)
        net_trades = net.get("trades") or []
        gross_trades = gross.get("trades") or []
        if not net_trades or not gross_trades:
            continue
        net_pips = np.asarray([float(trade["pnl"]) / trade["units"] / PIP for trade in net_trades])
        gross_pips = np.asarray([float(trade["pnl"]) / trade["units"] / PIP for trade in gross_trades])
        half_entry, half_exit, financing, reasons = [], [], [], {}
        for trade in net_trades:
            tape = tapes[trade["fold"]]
            entry_bar = int(np.searchsorted(tape.open_ns, ns(datetime.fromisoformat(trade["entry"]))))
            exit_bar = int(np.searchsorted(tape.open_ns, ns(datetime.fromisoformat(trade["exit"]))))
            half_entry.append((tape.ask_o[entry_bar] - tape.bid_o[entry_bar]) * TICK / PIP / 2)
            # For a stop or a target the exit happens inside this bar; its open spread stands in for the spread at the touch.
            half_exit.append((tape.ask_o[exit_bar] - tape.bid_o[exit_bar]) * TICK / PIP / 2)
            financing.append(float(trade["financing"]) / trade["units"] / PIP)
            reasons[trade["reason"]] = reasons.get(trade["reason"], 0) + 1
        label = LABELS[number]
        measured = float(gross_pips.mean() - net_pips.mean())
        parts = float(np.mean(half_entry) + np.mean(half_exit)) + 2 * slip + float(np.mean(financing))
        rows.append(
            {
                "instrument": instrument,
                "timeframe": timeframe,
                "label": f"{label['stop_pips']}p stop, {label['reward_risk']}:1, {label['hold']}m",
                "family": candidate["family"],
                "params": candidate["params"],
                "trades_net_run": len(net_trades),
                "trades_gross_run": len(gross_trades),
                "periods_run": [fold["fold_id"] for fold in net["folds"]],
                "gross_pips_per_trade": round(float(gross_pips.mean()), 3),
                "net_pips_per_trade": round(float(net_pips.mean()), 3),
                "cost_as_recorded_gross_minus_net": round(measured, 3),
                "half_spread_entry": round(float(np.mean(half_entry)), 3),
                "half_spread_exit_bar": round(float(np.mean(half_exit)), 3),
                "slippage": round(2 * slip, 3),
                "financing": round(float(np.mean(financing)), 3),
                "share_of_trades_financed": round(float(np.mean(np.asarray(financing) > 0)), 3),
                "sum_of_parts": round(parts, 3),
                # Mid quotes also move where stops and targets trigger and which later orders overlap, so the two runs are not the same trades.
                "path_difference": round(measured - parts, 3),
                "exit_reasons": reasons,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/snapshot")
    parser.add_argument("--models", default="research/models")
    parser.add_argument("--out", default="research/audit")
    parser.add_argument("--hours", default="all", help="'all' or comma-separated UTC entry hours for the probes")
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--financing", choices=("schedule", "proxy"), default="schedule", help="schedule: the dated rates of spec V2.0.4; proxy: the constant 6% / 2% of V1.1 to V1.5")
    parser.add_argument("--name", default=None, help="output file name; default cost_audit_v20.json for the schedule and cost_audit_proxy.json for the proxy")
    args = parser.parse_args()

    from atlas.atlas_core.instruments import TRADED_INSTRUMENTS
    from atlas.atlas_core.policy import cost_model_id, discovery_financing

    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    hours = list(range(24)) if args.hours == "all" else [int(part) for part in args.hours.split(",")]
    say = lambda line: print(f"{datetime.now(UTC).strftime('%H:%M:%S')}Z {line}", flush=True)  # noqa: E731
    schedule = discovery_financing() if args.financing == "schedule" else None

    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "window": [START.isoformat(), END.isoformat()],
        "note": "Pre-2024 M5 candles only. All P&L from atlas.execution.simulate under the discovery cost model. Pips per unit traded.",
        "cost_model": {
            "id": cost_model_id(DISCOVERY_CONFIG, schedule),
            "slippage_pips_per_fill": str(DISCOVERY_CONFIG.slippage_pips),
            "financing": "schedule of spec V2.0.4, identity " + schedule.identity if schedule is not None else f"constant rates: long {DISCOVERY_CONFIG.financing_long_annual}, short {DISCOVERY_CONFIG.financing_short_annual} a year",
            "fee_per_unit_side": str(DISCOVERY_CONFIG.fee_per_unit_side),
        },
        "spread": {},
        "probes": {},
        "identity": {},
        "stress": {},
        "model": [],
    }

    for instrument in ("EUR_USD", "GBP_USD", "EUR_GBP"):
        say(f"A. quoted spread: {instrument}")
        frame = load_m5(parquet_root, instrument)
        report["spread"][instrument] = spread_profile(frame)
        if instrument not in TRADED_INSTRUMENTS:
            continue  # a support pair: its candles feed signals and nothing is simulated on it (spec V2.0.2)
        say(f"B. probe trades: {instrument}, {len(hours)} entry hours x {len(PROBE_HOLDS)} holds x 2 sides, financing: {args.financing}")
        tape = prepare_tape(frame, schedule, instrument)
        table, worst = run_probes(tape, instrument, hours, say)
        report["probes"][instrument] = probe_summary(table)
        report["identity"][instrument] = worst
        report["stress"][instrument] = stress_check(tape, instrument)
        del frame, tape, table

    if not args.skip_model:
        for instrument, timeframe in (("EUR_USD", "M15"), ("EUR_USD", "H1")):
            say(f"C. prediction model costs: {instrument} {timeframe}")
            report["model"].extend(model_costs(parquet_root, Path(args.models), instrument, timeframe, say, proxy=schedule is None))

    target = out_dir / (args.name or ("cost_audit_v20.json" if schedule is not None else "cost_audit_proxy.json"))
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=1), encoding="utf-8")
    temporary.replace(target)
    say(f"written {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
