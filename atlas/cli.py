"""Command line. Discovery cannot be pointed at validation or holdout paths."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from atlas.atlas_core.splits import HoldoutLocked, LeakageError, assert_discovery_path
from atlas.atlas_core.version import NO_QUALIFIED_MODEL, SPEC_VERSION
from atlas.secrets import load_project_env, redact
from atlas.validation.access import AlreadyConsumed, consume_once

FOUNDATION = Path("docs/milestones/foundation_result.json")


def _foundation_ok() -> bool:
    if not FOUNDATION.exists():
        return False
    payload = json.loads(FOUNDATION.read_text(encoding="utf-8"))
    return payload.get("exit_code") == 0 and payload.get("spec_version") == SPEC_VERSION


def _require_foundation() -> int | None:
    if _foundation_ok():
        return None
    print("Foundational acceptance tests have not passed. Research will not start.")
    return 3


def cmd_probe(_args) -> int:
    token = os.environ.get("OANDA_API_TOKEN", "")
    host = os.environ.get("OANDA_API_HOST", "https://api-fxpractice.oanda.com")
    if not token:
        print("OANDA_API_TOKEN is not set. No request was sent and no history was fabricated.")
        return 2
    from atlas.data.oanda import OandaClient

    client = OandaClient(token, host)
    try:
        payload = client.get_candles("EUR_USD", {"price": "MBA", "granularity": "M5", "count": 1, "smooth": "false"})
    except Exception as exc:
        print(client.redact(str(exc)))
        return 2
    candles = payload.get("candles") or []
    print(json.dumps({"instrument": "EUR_USD", "received": len(candles), "host": host}))
    return 0


def cmd_audit(args) -> int:
    from atlas.data.snapshot import coverage_report
    import pandas as pd

    frame = pd.read_parquet(args.path)
    granularity = args.granularity
    print(json.dumps(coverage_report(frame, 0, granularity), default=str))
    return 0


def cmd_test(_args) -> int:
    import pytest

    return pytest.main(["-q", "tests"])


def cmd_research_local(args) -> int:
    blocked = _require_foundation()
    if blocked:
        return blocked
    try:
        assert_discovery_path(args.data)
    except LeakageError as exc:
        print(redact(str(exc)))
        return 2
    if not Path(args.data).exists():
        print("Discovery snapshot was not found. Research was not started.")
        return 2
    from atlas.atlas_core.instruments import TimeframeError
    from atlas.local_research.ledger import IncompatibleResume, LedgerLocationError
    from atlas.local_research.service import run_continuous

    try:
        run_continuous(
            Path(args.data),
            resume=True,
            minutes=args.minutes,
            workers=args.workers,
            timeframes=tuple(name.strip() for name in args.timeframes.split(",") if name.strip()),
            ledger_path=None if args.ledger is None else Path(args.ledger),
            max_trials=args.max_trials,
        )
    except (IncompatibleResume, LedgerLocationError, TimeframeError) as exc:
        print(redact(str(exc)))
        return 2
    return 0


def cmd_research_ml(args) -> int:
    blocked = _require_foundation()
    if blocked:
        return blocked
    try:
        assert_discovery_path(args.data)
    except LeakageError as exc:
        print(redact(str(exc)))
        return 2
    from atlas.ml_research.runner import run_ml

    if not Path(args.data).exists():
        print("Discovery snapshot was not found. ML research was not started.")
        return 2
    report = run_ml(Path(args.data), minutes=args.minutes, resume=args.resume, out_dir=None if args.out is None else Path(args.out))
    print(json.dumps({"selection": report["selection"], "hypotheses": report["hypotheses"], "warning": report["warning"]}))
    return 0


def cmd_research_screen(args) -> int:
    """Screen one written-down idea on three separate pre-2024 periods (spec V1.5.6)."""
    from atlas.local_research.screen import IDEAS, describe, run_screen

    if args.list or not args.idea:
        for name, idea in sorted(IDEAS.items()):
            print(f"{name}: {len(idea.variants())} variants. {idea.reason}")
        return 0
    blocked = _require_foundation()
    if blocked:
        return blocked
    try:
        assert_discovery_path(args.data)
    except LeakageError as exc:
        print(redact(str(exc)))
        return 2
    if args.idea not in IDEAS:
        print(f"Unknown idea. Known ideas: {', '.join(sorted(IDEAS))}")
        return 2
    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    body = run_screen(parquet_root, args.idea, out_dir=Path(args.out), say=lambda line: print(line, flush=True))
    for row in body["variants"][: args.show]:
        print(describe(row))
    print(
        json.dumps(
            {
                "idea": body["idea"],
                "variants": body["variants_in_idea"],
                "variants_screened_so_far": body["variants_screened_so_far"],
                "luck_hurdle_t": round(body["luck_hurdle_t"], 3),
                "positive_in_every_period": body["positive_in_every_period"],
                "passed": len(body["passed"]),
                "report_file": str(Path(args.out) / f"{body['idea']}.json"),
            }
        )
    )
    return 0


def cmd_report_book(args) -> int:
    """The book of everything that passed the screen, sized by the fall rule (spec V1.5.9). Pre-2024 candles only."""
    import gc
    import time

    try:
        assert_discovery_path(args.data)
    except LeakageError as exc:
        print(redact(str(exc)))
        return 2
    from atlas.local_research.autoscreen import _rebuild, closest_so_far
    from atlas.local_research.book import build_book

    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    screen_dir = Path(args.screen_dir)
    stop = screen_dir / "STOP_BOOK"
    while True:
        closest = []
        for row in closest_so_far(screen_dir, args.closest):
            candidate = _rebuild(row["variant"])
            if candidate is not None and row["t"] > 0:
                closest.append({**candidate, "name": row["name"]})
        try:
            build_book(parquet_root, screen_dir, closest=closest)
        except Exception:
            import traceback

            print("book step failed:", flush=True)
            traceback.print_exc()
        gc.collect()
        if not args.every:
            return 0
        wake = time.monotonic() + float(args.every) * 60
        while time.monotonic() < wake and not stop.exists():
            time.sleep(2)
        if stop.exists():
            print("book refresh stopped by the stop file", flush=True)
            return 0


def cmd_report_persistence(args) -> int:
    """Do early winners in a discovery ledger stay ahead later? Read-only."""
    from atlas.local_research.persistence import describe, persistence_report

    ledger_path = Path(args.ledger)
    if not ledger_path.exists():
        print("Ledger was not found.")
        return 2
    report = persistence_report(ledger_path)
    for line in describe(report):
        print(line)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


def cmd_report_validate_screen(args) -> int:
    """Validation score on 2024 onward for variants that passed the idea screen. Once each, logged."""
    from atlas.validation.screen_watch import snapshot_scorer, validate_passed, watch

    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    if args.watch:
        watch(parquet_root, Path(args.screen_dir), poll_seconds=args.poll)
        return 0
    fresh = validate_passed(Path(args.screen_dir), snapshot_scorer(parquet_root))
    print(json.dumps({"newly_validated": fresh}))
    return 0


def cmd_research_crosspair(args) -> int:
    """Run the closest and passed EUR_USD variants on another pair, unchanged (spec V1.5.8)."""
    blocked = _require_foundation()
    if blocked:
        return blocked
    try:
        assert_discovery_path(args.data)
    except LeakageError as exc:
        print(redact(str(exc)))
        return 2
    from atlas.local_research.crosspair import run_crosspair

    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    try:
        body = run_crosspair(parquet_root, instrument=args.instrument, out_dir=Path(args.out), count=args.count)
    except ValueError as exc:
        # Spec V2.0.2: only EUR_USD is simulated, so there is no other pair to carry an idea to.
        print(redact(str(exc)))
        return 2
    for row in body["rows"]:
        periods = " ".join("none" if value is None else f"{value * 100:+.3f}%" for value in row["periods"].values())
        t = "none" if row["t"] is None else f"{row['t']:+.2f}"
        r = "none" if row["r_per_month"] is None else f"{row['r_per_month']:+.2f}R a month"
        print(f"{row['idea'][:40]:40} EUR_USD t {row['home_t']:+.2f} | {body['instrument']} t {t}, {r}, periods {periods}, up in all: {row['positive_in_every_period']}, passed: {row['passed']}")
    return 0


def cmd_research_discover(args) -> int:
    """The research engine of spec V2.0.16: hypotheses, relationship tests, strategies only where justified. Pre-2024 candles only."""
    blocked = _require_foundation()
    if blocked:
        return blocked
    try:
        assert_discovery_path(args.data)
    except LeakageError as exc:
        print(redact(str(exc)))
        return 2
    from atlas.research_engine.engine import run_engine
    from atlas.research_engine.hypotheses import ollama_transport

    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    if not parquet_root.exists():
        print("Discovery snapshot was not found. Research was not started.")
        return 2
    transport = None if args.no_model else ollama_transport(args.model)
    run_engine(parquet_root, out_dir=Path(args.out), screen_dir=Path(args.screen_dir), memory_dir=Path(args.memory), minutes=args.minutes, max_turns=args.max_turns, transport=transport,
               use_ml=not args.no_ml, device=args.device, inbox=Path(args.inbox))
    return 0


def cmd_research_learn(args) -> int:
    """The training run of the machine learning engine (spec V2.0.18). Pre-2024 M5 and higher candles only; writes a bundle and nothing else."""
    blocked = _require_foundation()
    if blocked:
        return blocked
    try:
        assert_discovery_path(args.data)
    except LeakageError as exc:
        print(redact(str(exc)))
        return 2
    import faulthandler

    from atlas.research_engine import families, trainer

    # If a library ends the interpreter, say where: on Colab that is the only clue to which model family did it.
    faulthandler.enable()
    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    if not parquet_root.exists():
        print("Discovery snapshot was not found. Training was not started.")
        return 2

    def listed(text, allowed):
        return tuple(allowed) if text in (None, "", "all") else tuple(part.strip() for part in text.split(",") if part.strip())

    try:
        plan = None if not args.plan else tuple((part.split(":")[0].strip().upper(), int(part.split(":")[1])) for part in args.plan.split(",") if part.strip())
        chosen = listed(args.families, families.FAMILIES)
        objectives = listed(args.objectives, trainer.OBJECTIVES)
        feature_sets = tuple(part.strip() for part in args.feature_sets.split(",") if part.strip())
        history = trainer.History.from_snapshot(parquet_root)
        if args.smoke:
            return 1 if trainer.smoke(history, family_names=chosen, objectives=objectives, device=args.device)["failures"] else 0
        trainer.run_training(history, Path(args.out), plan=plan, objectives=objectives, family_names=chosen, feature_sets=feature_sets, search=args.search, minutes=args.minutes,
                             device=args.device, retry=args.retry)
    except (ValueError, IndexError) as exc:
        print(redact(f"Training was not started: {exc}"))
        return 2
    return 0


def cmd_research_model(args) -> int:
    """Train the prediction model walk-forward on this computer and put its signals through the screen (spec V1.5.11)."""
    blocked = _require_foundation()
    if blocked:
        return blocked
    try:
        assert_discovery_path(args.data)
    except LeakageError as exc:
        print(redact(str(exc)))
        return 2
    from datetime import datetime, timezone

    import pandas as pd

    from atlas.local_research.autoscreen import run_idea
    from atlas.local_research.evaluate import DiscoveryContext
    from atlas.local_research.screen import SCREEN_FOLDS, describe
    from atlas.ml_research.predictor import attach_predictions, model_candidates, predictions_path, train_model

    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    say = lambda line: print(line, flush=True)  # noqa: E731
    train_model(parquet_root, args.instrument, args.timeframe, out_dir=Path(args.models), device=args.device, say=say)
    context = DiscoveryContext.from_snapshot(parquet_root, timeframes=(args.timeframe,), folds=SCREEN_FOLDS, instrument=args.instrument)
    attach_predictions(context, args.timeframe, pd.read_parquet(predictions_path(Path(args.models), args.instrument, args.timeframe)))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"prediction_model_{args.instrument.lower()}_{args.timeframe.lower()}"
    reason = (
        "Gradient-boosted trees trained walk-forward on earlier years predict the result of buying minus selling under a fixed exit. "
        "Trade where the prediction is far enough from zero. Every month judged is one the model had not trained on."
    )
    record = run_idea(context, Path(args.out), -1, "predictor", name, reason, model_candidates(args.instrument, args.timeframe), say, label=f"{name}_{stamp}")
    report = json.loads((Path(args.out) / record["report"]).read_text(encoding="utf-8"))
    for row in report["variants"]:
        print(describe(row))
    return 0


def cmd_research_auto(args) -> int:
    """Propose and screen ideas without supervision (spec V1.5.7)."""
    blocked = _require_foundation()
    if blocked:
        return blocked
    try:
        assert_discovery_path(args.data)
    except LeakageError as exc:
        print(redact(str(exc)))
        return 2
    from atlas.local_research.autoscreen import ollama_transport, run_auto

    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    transport = None if args.no_model else ollama_transport(args.model)
    run_auto(parquet_root, out_dir=Path(args.out), minutes=args.minutes, max_ideas=args.max_ideas, transport=transport)
    return 0


def cmd_import(args) -> int:
    from atlas.registry.importer import ArtifactError, import_artifact

    try:
        destination = import_artifact(Path(args.source), Path(args.registry))
    except ArtifactError as exc:
        print(str(exc))
        return 2
    print(destination)
    return 0


def cmd_report(args) -> int:
    """Read-only. The ledger is opened without write access and is never altered."""
    from atlas.local_research.dashboard import serve, summary

    if args.kind == "candidate":
        return cmd_report_candidate(args)
    if args.kind == "shortlist":
        return cmd_report_shortlist(args)
    if args.kind == "refresh":
        return cmd_report_refresh(args)
    if args.kind == "persistence":
        return cmd_report_persistence(args)
    if args.kind == "book":
        return cmd_report_book(args)
    if args.kind == "validate-screen":
        return cmd_report_validate_screen(args)
    if getattr(args, "serve", False):
        serve(Path(args.ledger), args.port)
        return 0
    payload = summary(Path(args.ledger))
    payload["warning"] = "discovery score is not a realized return"
    if not payload.get("verdicts", {}).get("QUALIFIED"):
        payload["token"] = NO_QUALIFIED_MODEL
    print(json.dumps(payload, indent=2))
    return 0


def _pick_candidate(ledger_path: Path, args) -> dict | None:
    """Stored payload of the requested candidate, read without write access."""
    import sqlite3

    conn = sqlite3.connect(f"file:{Path(ledger_path).resolve().as_posix()}?mode=ro", uri=True)
    try:
        if args.id:
            row = conn.execute(
                "SELECT fold_metrics_json FROM trials WHERE status='COMPLETE' AND candidate_hash LIKE ? ORDER BY candidate_hash LIMIT 1",
                (args.id + "%",),
            ).fetchone()
        else:
            where = "status='COMPLETE' AND score IS NOT NULL"
            values: list = []
            if args.slice:
                where += " AND slice_key=?"
                values.append(args.slice)
            if args.qualified:
                where += " AND qualified=1"
            # Qualified candidates rank first, then the score. This picks what to print; it is not a second score.
            row = conn.execute(
                f"SELECT fold_metrics_json FROM trials WHERE {where} ORDER BY qualified DESC, score DESC, candidate_hash LIMIT 1",
                values,
            ).fetchone()
        return None if row is None else json.loads(row[0])
    finally:
        conn.close()


def cmd_report_candidate(args) -> int:
    try:
        assert_discovery_path(args.data)
    except LeakageError as exc:
        print(redact(str(exc)))
        return 2
    from atlas.local_research.report import candidate_report, multiple_testing, scored_counts

    ledger_path = Path(args.ledger)
    if not ledger_path.exists():
        print("Ledger was not found.")
        return 2
    stored = _pick_candidate(ledger_path, args)
    if stored is None:
        print(NO_QUALIFIED_MODEL if args.qualified else "No scored candidate matches.")
        return 2
    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    report = candidate_report(parquet_root, stored, stress=not args.no_stress, history=not args.no_history)
    in_slice, total = scored_counts(ledger_path, stored["slice"])
    pooled = [value for fold in report["replay"]["folds"] for value in fold["monthly_returns"]]
    report["multiple_testing"] = multiple_testing(in_slice, total, pooled)
    trades = report.pop("trades")
    out_dir = Path(args.out) if args.out else ledger_path.parent / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{stored['candidate_hash'][:16]}.json"
    target.write_text(json.dumps({**report, "trades": trades}, indent=2, default=str), encoding="utf-8")
    report["report_file"] = str(target)
    print(json.dumps(report, indent=2, default=str))
    return 0


def cmd_report_refresh(args) -> int:
    """Shortlist checks, validation scores and the account figure, once or on an interval.

    This is the one command that opens 2024-or-later candles. It runs apart from
    the search and logs every opening to research/validation/access_log.jsonl.
    """
    from atlas.validation.refresh import refresh_forever, refresh_once

    ledger_path = Path(args.ledger)
    if not ledger_path.exists():
        print("Ledger was not found.")
        return 2
    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    options = dict(stress=not args.no_stress, history=not args.no_history)
    if args.once:
        print(json.dumps(refresh_once(parquet_root, ledger_path, **options)))
        return 0
    refresh_forever(parquet_root, ledger_path, every_minutes=args.every, poll_seconds=args.poll, **options)
    return 0


def cmd_report_shortlist(args) -> int:
    """The best qualified candidate of every slice, replayed with stress, history and the luck benchmark."""
    try:
        assert_discovery_path(args.data)
    except LeakageError as exc:
        print(redact(str(exc)))
        return 2
    import sqlite3

    from atlas.local_research.ledger import SCOPE_SLICE_QUALIFIED
    from atlas.local_research.report import ReportBuilder, multiple_testing, scored_counts, shortlist_row

    ledger_path = Path(args.ledger)
    if not ledger_path.exists():
        print("Ledger was not found.")
        return 2
    conn = sqlite3.connect(f"file:{ledger_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        stored = [
            json.loads(row[0])
            for row in conn.execute(
                """
                SELECT t.fold_metrics_json FROM best_so_far b JOIN trials t ON t.candidate_hash = b.candidate_hash
                WHERE b.scope=? AND t.status='COMPLETE' ORDER BY b.score DESC
                """,
                (SCOPE_SLICE_QUALIFIED,),
            )
        ]
    finally:
        conn.close()
    if not stored:
        print(json.dumps({"selection": NO_QUALIFIED_MODEL, "rows": []}))
        return 0
    snapshot = Path(args.data)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    builder = ReportBuilder(parquet_root, sorted({item["timeframe"] for item in stored}), stress=not args.no_stress, history=not args.no_history)
    rows = []
    reports = []
    for item in stored:
        report = builder.build(item, keep_trades=False)
        in_slice, total = scored_counts(ledger_path, item["slice"])
        pooled = [value for fold in report["replay"]["folds"] for value in fold["monthly_returns"]]
        report["multiple_testing"] = multiple_testing(in_slice, total, pooled)
        rows.append(shortlist_row(report))
        reports.append(report)
        print(json.dumps(rows[-1], default=str), flush=True)
    from datetime import datetime, timezone

    from atlas.local_research.dashboard import shortlist_path

    # The report page reads this file from next to the ledger and shows the checks beside the scores.
    target = Path(args.out) / f"shortlist_{ledger_path.stem}.json" if args.out else shortlist_path(ledger_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "warning": "discovery score is not a realized return",
        "ledger": str(ledger_path),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "rows": rows,
        "reports": reports,
    }
    target.write_text(json.dumps(body, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"report_file": str(target), "candidates": len(rows)}))
    return 0


def cmd_validate(args) -> int:
    if args.year != 2024:
        print("validation accepts only --year 2024")
        return 2
    try:
        consume_once(Path(args.receipt), {"kind": "validation", "year": 2024, "manifest": args.frozen_manifest})
    except AlreadyConsumed as exc:
        print(str(exc))
        return 2
    print("validation receipt written; no parameter search was run")
    return 0


def cmd_holdout(args) -> int:
    if not args.explicit_unlock:
        print("holdout is locked")
        return 2
    try:
        from atlas.data.snapshot import load_snapshot

        load_snapshot(Path(args.root), "holdout", explicit_unlock=True, access_log=Path(args.access_log))
    except HoldoutLocked as exc:
        print(str(exc))
        return 2
    try:
        consume_once(Path(args.receipt), {"kind": "holdout", "manifest": args.frozen_manifest})
    except AlreadyConsumed as exc:
        print(str(exc))
        return 2
    print("holdout access recorded; no retuning was run")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atlas")
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data")
    data_sub = data.add_subparsers(dest="action", required=True)
    data_sub.add_parser("probe")
    download = data_sub.add_parser("download")
    download.add_argument("--start", required=True)
    download.add_argument("--end", required=True)
    download.add_argument("--root", required=True)
    audit = data_sub.add_parser("audit")
    audit.add_argument("--path", required=True)
    audit.add_argument("--granularity", default="M5")

    sub.add_parser("test")

    research = sub.add_parser("research")
    research_sub = research.add_subparsers(dest="engine", required=True)
    local = research_sub.add_parser("local")
    local.add_argument("--resume", action="store_true")
    local.add_argument("--data", required=True)
    local.add_argument("--minutes", type=float, default=None, help="stop after this many minutes; default runs until stopped")
    local.add_argument("--workers", type=int, default=None)
    local.add_argument("--timeframes", default="M5,M15,M30,H1,H4,D", help="research timeframes; M5 is always searched first")
    local.add_argument("--ledger", default=None, help="default research/discovery/discovery_v15.sqlite")
    local.add_argument("--max-trials", type=int, default=None)
    screen = research_sub.add_parser("screen", help="judge one written-down idea on three separate pre-2024 periods")
    screen.add_argument("--data", default="data/snapshot")
    screen.add_argument("--idea", default=None)
    screen.add_argument("--list", action="store_true", help="list the ideas and stop")
    screen.add_argument("--out", default="research/screen")
    screen.add_argument("--show", type=int, default=12, help="variants to print, best first")
    auto = research_sub.add_parser("auto", help="propose ideas (backlog, local model, sampler) and screen each one, unattended")
    auto.add_argument("--data", default="data/snapshot")
    auto.add_argument("--out", default="research/screen")
    auto.add_argument("--minutes", type=float, default=None, help="stop after this many minutes; default runs until research/screen/STOP exists")
    auto.add_argument("--max-ideas", type=int, default=None)
    auto.add_argument("--model", default="qwen3.5:9b", help="Ollama model on this computer")
    auto.add_argument("--no-model", action="store_true", help="backlog and sampler only")
    discover = research_sub.add_parser("discover", help="the research engine: hypotheses, relationship tests, strategies only where a relationship pays its costs")
    discover.add_argument("--data", default="data/snapshot")
    discover.add_argument("--out", default="research/engine", help="report, status and the STOP file")
    discover.add_argument("--screen-dir", default="research/screen", help="where everything tried is counted")
    discover.add_argument("--memory", default="research/memory")
    discover.add_argument("--minutes", type=float, default=None, help="stop after this many minutes; default runs until research/engine/STOP exists")
    discover.add_argument("--max-turns", type=int, default=None)
    discover.add_argument("--model", default="qwen3.5:9b", help="Ollama model on this computer")
    discover.add_argument("--no-model", action="store_true", help="catalog and sampler only")
    discover.add_argument("--no-ml", action="store_true", help="train no prediction models")
    discover.add_argument("--device", default="cuda", help="where gradient-boosted trees are trained: cuda for the graphics card, cpu otherwise")
    discover.add_argument("--inbox", default="research/ml_inbox", help="folder that bundles of `atlas research learn` are copied into; each model in it is counted and judged")
    learn = research_sub.add_parser("learn", help="the machine learning engine's training run, on Colab or here: writes a bundle for the research engine to take in")
    learn.add_argument("--data", required=True, help="the discovery snapshot or cache: pre-2024 M5 and higher candles")
    learn.add_argument("--out", default="research/ml_engine", help="the bundle folder; a run goes on from what is already in it")
    learn.add_argument("--minutes", type=float, default=None, help="stop after this many minutes; run again to go on. Creating STOP in the bundle folder stops it too")
    learn.add_argument("--search", default="standard", choices=("small", "standard", "large"), help="settings compared for (linear, trees, networks): small 2/3/2, standard 3/6/4, large 5/12/8")
    learn.add_argument("--families", default="all", help="comma-separated: linear, xgboost, lightgbm, catboost, mlp, tcn, gru, lstm, transformer")
    learn.add_argument("--objectives", default="all", help="comma-separated: move, direction, outcome")
    learn.add_argument("--feature-sets", default="all", help="all, own (EUR_USD's features only), or all,own to answer whether the other pairs help")
    learn.add_argument("--plan", default=None, help="timeframes and holds in minutes, such as D:7200,H4:5760; default is the written plan of seven")
    learn.add_argument("--device", default="auto", help="auto uses the graphics card when there is one; cuda or cpu to force")
    learn.add_argument("--smoke", action="store_true", help="fit each family once, briefly, and report only whether it ran; writes nothing and shows no result")
    learn.add_argument("--retry", action="store_true", help="try again the models that were left out because the process ended twice while they were being trained")
    model = research_sub.add_parser("model", help="train the prediction model walk-forward on this computer and screen its signals")
    model.add_argument("--data", default="data/snapshot")
    model.add_argument("--out", default="research/screen")
    model.add_argument("--models", default="research/models")
    model.add_argument("--instrument", default="EUR_USD")
    model.add_argument("--timeframe", default="M15")
    model.add_argument("--device", default="cuda", help="cuda for the graphics card, cpu otherwise")
    cross = research_sub.add_parser("crosspair", help="run the closest and passed EUR_USD variants on another pair, unchanged")
    cross.add_argument("--data", default="data/snapshot")
    cross.add_argument("--out", default="research/screen")
    cross.add_argument("--instrument", default="GBP_USD")
    cross.add_argument("--count", type=int, default=10, help="closest ideas to carry over, beside everything that passed")
    ml = research_sub.add_parser("ml")
    ml.add_argument("--resume", action="store_true")
    ml.add_argument("--minutes", type=int, required=True)
    ml.add_argument("--data", required=True)
    ml.add_argument("--out", default=None, help="default research/ml")

    registry = sub.add_parser("registry")
    registry_sub = registry.add_subparsers(dest="action", required=True)
    imp = registry_sub.add_parser("import")
    imp.add_argument("--source", required=True)
    imp.add_argument("--registry", required=True)

    report = sub.add_parser("report")
    report_sub = report.add_subparsers(dest="kind", required=True)
    disc = report_sub.add_parser("discovery")
    disc.add_argument("--ledger", default="research/discovery/discovery_v15.sqlite")
    disc.add_argument("--serve", action="store_true")
    disc.add_argument("--port", type=int, default=8765)
    cand = report_sub.add_parser("candidate", help="replay one candidate through the simulator and print everything")
    cand.add_argument("--ledger", default="research/discovery/discovery_v15.sqlite")
    cand.add_argument("--data", required=True)
    cand.add_argument("--id", default=None, help="candidate hash or a unique prefix; default is the best in the ledger")
    cand.add_argument("--slice", default=None, help="for example month:1 or weekday:2")
    cand.add_argument("--qualified", action="store_true", help="only a candidate that passed every gate")
    cand.add_argument("--no-stress", action="store_true")
    cand.add_argument("--no-history", action="store_true")
    cand.add_argument("--out", default=None)
    short = report_sub.add_parser("shortlist", help="best qualified candidate of every slice, with stress, history and the luck benchmark")
    short.add_argument("--ledger", default="research/discovery/discovery_v15.sqlite")
    short.add_argument("--data", required=True)
    short.add_argument("--no-stress", action="store_true")
    short.add_argument("--no-history", action="store_true")
    short.add_argument("--out", default=None)
    fresh = report_sub.add_parser("refresh", help="shortlist checks, validation scores on 2024 onward and the account figure, for the report page")
    fresh.add_argument("--ledger", default="research/discovery/discovery_v15.sqlite")
    fresh.add_argument("--data", required=True)
    fresh.add_argument("--every", type=float, default=60, help="minutes between full passes (slow checks and the account figure)")
    fresh.add_argument("--poll", type=float, default=20, help="seconds between looks at the ledger for a new slice leader to validate")
    fresh.add_argument("--once", action="store_true")
    fresh.add_argument("--no-stress", action="store_true")
    fresh.add_argument("--no-history", action="store_true")
    book = report_sub.add_parser("book", help="everything that passed the screen run together, with risk sized to a 12% worst fall")
    book.add_argument("--data", default="data/snapshot")
    book.add_argument("--screen-dir", default="research/screen")
    book.add_argument("--closest", type=int, default=5, help="closest ideas to show as if they were a book")
    book.add_argument("--every", type=float, default=None, help="repeat every this many minutes until research/screen/STOP_BOOK exists")
    persist = report_sub.add_parser("persistence", help="do the early winners of a discovery ledger stay ahead later?")
    persist.add_argument("--ledger", default="research/discovery/discovery_v15.sqlite")
    persist.add_argument("--out", default=None)
    vscreen = report_sub.add_parser("validate-screen", help="validation score for variants that passed the idea screen")
    vscreen.add_argument("--data", required=True)
    vscreen.add_argument("--screen-dir", default="research/screen")
    vscreen.add_argument("--watch", action="store_true", help="keep running and validate each variant as soon as it passes")
    vscreen.add_argument("--poll", type=float, default=30, help="seconds between looks")

    validate = sub.add_parser("validate")
    validate.add_argument("--year", type=int, required=True)
    validate.add_argument("--frozen-manifest", required=True)
    validate.add_argument("--receipt", required=True)

    holdout = sub.add_parser("holdout")
    holdout.add_argument("--frozen-manifest", required=True)
    holdout.add_argument("--explicit-unlock", action="store_true")
    holdout.add_argument("--root", required=True)
    holdout.add_argument("--receipt", required=True)
    holdout.add_argument("--access-log", required=True)
    return parser


def main(argv=None) -> int:
    load_project_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "data" and args.action == "probe":
        return cmd_probe(args)
    if args.command == "data" and args.action == "audit":
        return cmd_audit(args)
    if args.command == "data" and args.action == "download":
        token = os.environ.get("OANDA_API_TOKEN", "")
        if not token:
            print("OANDA_API_TOKEN is not set. No request was sent and no history was fabricated.")
            return 2
        from datetime import datetime
        from atlas.data.download import download_instruments
        from atlas.data.oanda import OandaClient
        from atlas.atlas_core.instruments import acquisition_pairs
        from atlas.atlas_core.timealign import UTC

        client = OandaClient(token, os.environ.get("OANDA_API_HOST", "https://api-fxpractice.oanda.com"))
        start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
        end = datetime.fromisoformat(args.end).replace(tzinfo=UTC)
        pairs = acquisition_pairs(include_eurusd_m1=False)
        errors = {}
        manifest = None
        for instrument, granularity in pairs:
            one = download_instruments(client, Path(args.root), [instrument], [granularity], start, end)
            errors.update(one["errors"])
            manifest = one["manifest"]
        result = {"errors": errors, "manifest": manifest}
        print(json.dumps({"errors": result["errors"]}, default=str))
        return 0 if not result["errors"] else 1
    if args.command == "test":
        return cmd_test(args)
    if args.command == "research" and args.engine == "local":
        return cmd_research_local(args)
    if args.command == "research" and args.engine == "ml":
        return cmd_research_ml(args)
    if args.command == "research" and args.engine == "screen":
        return cmd_research_screen(args)
    if args.command == "research" and args.engine == "auto":
        return cmd_research_auto(args)
    if args.command == "research" and args.engine == "crosspair":
        return cmd_research_crosspair(args)
    if args.command == "research" and args.engine == "discover":
        return cmd_research_discover(args)
    if args.command == "research" and args.engine == "learn":
        return cmd_research_learn(args)
    if args.command == "research" and args.engine == "model":
        return cmd_research_model(args)
    if args.command == "registry":
        return cmd_import(args)
    if args.command == "report":
        return cmd_report(args)
    if args.command == "validate":
        return cmd_validate(args)
    if args.command == "holdout":
        return cmd_holdout(args)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())
