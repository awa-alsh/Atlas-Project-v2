"""Read-only discovery report. This is the local status page, not a trading dashboard.

The page shows the single discovery score, and beside it what a separate
process computed: the checks on each slice's best model and its validation score
on 2024 onward. Every number comes from
`atlas.execution.simulate` output. The page only reads; it never writes.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from atlas.atlas_core.metrics import MIN_TRADES_PER_YEAR, OBJECTIVE_ID, SCORE_TARGET
from atlas.local_research.ledger import SCOPE_SLICE, SCOPE_SLICE_QUALIFIED

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def default_ledger() -> Path:
    return Path("research") / "discovery" / "discovery_v15.sqlite"


def slice_label(key: str) -> str:
    name, _, value = str(key).partition(":")
    if name == "month" and value.isdigit():
        return MONTHS[int(value) - 1]
    if name == "weekday" and value.isdigit():
        return WEEKDAYS[int(value)]
    if name == "hour" and value.isdigit():
        return f"{int(value):02d}:00 UTC"
    if name == "session":
        return value
    return "all data"


def _connect(ledger_path: Path):
    path = Path(ledger_path).resolve()
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


def shortlist_path(ledger_path: Path) -> Path:
    """Where `atlas report shortlist` writes its checks for this ledger."""
    ledger_path = Path(ledger_path)
    return ledger_path.parent / "reports" / f"shortlist_{ledger_path.stem}.json"


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return body if isinstance(body, dict) else {}


def load_shortlist(ledger_path: Path) -> list[dict]:
    """Stress, history, luck and validation checks of the best qualified candidate of each slice, if they were run."""
    return list(_read_json(shortlist_path(ledger_path)).get("rows") or [])


def screen_dir_for(ledger_path: Path) -> Path:
    """The idea screen's folder: `research/screen` beside `research/discovery`."""
    return Path(ledger_path).parent.parent / "screen"


def _pct(value, digits: int = 3) -> str:
    """A fraction as a signed percentage: 0.00016 is +0.016%."""
    return "" if value is None else f"{float(value) * 100:+.{digits}f}%"


def _best_version(screen_dir: Path, line: dict) -> dict:
    """The money figures of an idea's best version (highest t), from its report. Empty when the report cannot be read."""
    if not line.get("report"):
        return {}
    try:
        rows = json.loads((Path(screen_dir) / line["report"]).read_text(encoding="utf-8")).get("variants") or []
    except (OSError, ValueError):
        return {}
    # The best version that was judged on every period. One with too few trades has no score and does not count.
    rows = [row for row in rows if row.get("score") is not None and row.get("t") is not None]
    if not rows:
        return {}
    row = max(rows, key=lambda item: item["t"])
    stop_words = f"{row.get('stop_pips')} pips" if not row.get("range_stop") else f"{row['range_stop'] / 10:.1f}x the recent range"
    where = "" if not row.get("calendar") else " " + ", ".join(f"{key} {value}" for key, value in row["calendar"].items())
    return {
        "t": row.get("t"),
        "score": row.get("score"),
        "periods": {name: period.get("score") for name, period in (row.get("periods") or {}).items()},
        "max_drawdown": row.get("max_drawdown"),
        "trades": row.get("closed_trades"),
        "per_trade_r": row.get("per_trade_r"),
        "trades_per_month": None if not row.get("months") else row.get("closed_trades", 0) / row["months"],
        "r_per_month": None if not row.get("months") or row.get("per_trade_r") is None else row["per_trade_r"] * row.get("closed_trades", 0) / row["months"],
        "settings": f"{row.get('instrument', 'EUR_USD')} {row.get('timeframe')} {row.get('family')} {json.dumps(row.get('params'))}{where}; stop {stop_words}, target {row.get('reward_risk')}x, hold {row.get('hold')} min",
    }


def load_screen(screen_dir: Path, recent: int = 25) -> dict:
    """What the idea screen has done so far, from the files it writes. Read-only."""
    screen_dir = Path(screen_dir)
    out = {"exists": False, "ideas": 0, "screened": 0, "hurdle": None, "by_origin": {}, "recent": [], "passes": [], "validated": {}, "closest": [], "book": {}}
    log = screen_dir / "screen_log.jsonl"
    index = screen_dir / "auto_index.jsonl"
    try:
        if log.exists():
            out["screened"] = sum(1 for line in log.read_text(encoding="utf-8").splitlines() if line.strip())
        lines = []
        if index.exists():
            lines = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return out
    out["exists"] = bool(out["screened"])
    out["hurdle"] = math.sqrt(2.0 * math.log(max(out["screened"], 2)))
    out["ideas"] = len(lines)
    for line in lines:
        origin = line.get("origin", "")
        out["by_origin"][origin] = out["by_origin"].get(origin, 0) + 1
    out["recent"] = [{**line, "best": _best_version(screen_dir, line)} for line in lines[-recent:][::-1]]
    out["passes"] = [line for line in lines if line.get("passed")]
    # The ideas that came nearest, one row per idea: a refinement counts with the idea it started from.
    seen = set()
    for line in sorted((line for line in lines if line.get("best_t") is not None), key=lambda line: -line["best_t"]):
        root = str(line.get("name", ""))
        while root.startswith("refine_"):
            root = root[len("refine_"):]
        if root in seen:
            continue
        best = _best_version(screen_dir, line)
        if not best:
            continue
        seen.add(root)
        out["closest"].append({**line, "root": root, "best": best, "best_t": best["t"]})
        if len(out["closest"]) >= 45:
            break
    out["closest"] = sorted(out["closest"], key=lambda line: -line["best_t"])[:5]
    out["book"] = _read_json(screen_dir / "book.json")
    results = _read_json(screen_dir / "validated.json").get("results") or []
    out["validated"] = {item["candidate_hash"]: item for item in results if isinstance(item, dict) and "candidate_hash" in item}
    return out


def load_state(ledger_path: Path, recent: int = 60) -> dict:
    """Everything the page needs, read without writing to the ledger."""
    state = {"exists": False, "meta": {}, "counts": {}, "verdicts": {}, "best": {}, "tried": {}, "qualified": [], "recent": [], "target": 0, "history": 0, "shortlist": [], "validation": {}}
    state["screen"] = load_screen(screen_dir_for(ledger_path))
    if not Path(ledger_path).exists():
        return state
    checks = _read_json(shortlist_path(ledger_path))
    state["shortlist"] = list(checks.get("rows") or [])
    state["validation"] = checks.get("validation") or {}
    state["checked_utc"] = checks.get("generated_utc")
    conn = _connect(ledger_path)
    try:
        state["meta"] = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        columns = {row[1] for row in conn.execute("PRAGMA table_info(trials)")}
        if "score" not in columns or state["meta"].get("objective") != OBJECTIVE_ID:
            state["foreign"] = True
            return state
        state["exists"] = True
        state["counts"] = dict(conn.execute("SELECT status, COUNT(*) FROM trials GROUP BY status").fetchall())
        # A batch finishes in a few seconds, so a refresh usually sees no RUNNING row.
        # The newest trial in that window is the slice the search is on.
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=20)).isoformat()
        running = conn.execute(
            "SELECT slice_key FROM trials WHERE status='RUNNING' AND slice_key IS NOT NULL ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        if running is None:
            running = conn.execute(
                "SELECT slice_key FROM trials WHERE slice_key IS NOT NULL AND heartbeat_utc >= ? ORDER BY heartbeat_utc DESC LIMIT 1",
                (cutoff,),
            ).fetchone()
        state["training"] = [] if running is None else [running[0]]
        state["verdicts"] = dict(conn.execute("SELECT verdict, COUNT(*) FROM trials WHERE status='COMPLETE' GROUP BY verdict").fetchall())
        state["tried"] = {
            row[0]: {"scored": row[1], "all": row[2]}
            for row in conn.execute(
                "SELECT slice_key, SUM(CASE WHEN score IS NOT NULL THEN 1 ELSE 0 END), COUNT(*) FROM trials WHERE status='COMPLETE' GROUP BY slice_key"
            )
        }
        for slice_key, scope, score, metrics in conn.execute(
            """
            SELECT b.slice_key, b.scope, b.score, t.fold_metrics_json
            FROM best_so_far b LEFT JOIN trials t ON t.candidate_hash = b.candidate_hash
            WHERE b.scope IN (?, ?)
            """,
            (SCOPE_SLICE, SCOPE_SLICE_QUALIFIED),
        ):
            state["best"].setdefault(slice_key, {})[scope] = {"score": score, "metrics": json.loads(metrics) if metrics else None}
        state["qualified"] = [
            json.loads(row[0])
            for row in conn.execute(
                "SELECT fold_metrics_json FROM trials WHERE status='COMPLETE' AND qualified=1 ORDER BY score DESC LIMIT 25"
            )
        ]
        state["target"] = conn.execute(
            "SELECT COUNT(*) FROM trials WHERE status='COMPLETE' AND qualified=1 AND score >= ?", (SCORE_TARGET,)
        ).fetchone()[0]
        state["history"] = conn.execute("SELECT COUNT(*) FROM best_history WHERE scope=?", (SCOPE_SLICE,)).fetchone()[0]
        state["recent"] = [
            json.loads(row[0])
            for row in conn.execute(
                "SELECT fold_metrics_json FROM trials WHERE status='COMPLETE' AND score IS NOT NULL ORDER BY rowid DESC LIMIT ?",
                (int(recent),),
            )
        ]
    except sqlite3.OperationalError:
        return state
    finally:
        conn.close()
    return state


def _score(value) -> str:
    return "" if value is None else f"{float(value):+.5f}"


def _shape(metrics: dict) -> str:
    stop = metrics.get("stop_pips")
    ratio = metrics.get("reward_risk")
    return f"{stop} pip stop, {ratio}:1, {metrics.get('hold')} min, {metrics.get('direction', 'both')}"


def _gates(metrics: dict) -> str:
    if metrics.get("qualified"):
        return "qualified"
    return "unqualified: " + ", ".join(str(reason) for reason in metrics.get("reasons") or [])


def _best_row(label: str, record: dict | None, tried: dict | None, *, training: bool = False) -> str:
    count = "" if not tried else f"{tried.get('scored', 0)} / {tried.get('all', 0)}"
    css = " class='training'" if training else ""
    name = escape(label) + (" <span class='now'>training</span>" if training else "")
    scored = (record or {}).get(SCOPE_SLICE)
    if scored is None or scored.get("metrics") is None:
        return f"<tr{css}><td>{name}</td><td colspan='11'>no scored trial yet</td><td>{escape(count)}</td></tr>"
    metrics = scored["metrics"]
    qualified = (record or {}).get(SCOPE_SLICE_QUALIFIED)
    m1 = metrics.get("m1") or {}
    return (
        f"<tr{css}>"
        f"<td>{name}</td>"
        f"<td>{escape(_score(scored['score']))}</td>"
        f"<td>{escape(str(metrics.get('eligible_months', '')))}</td>"
        f"<td>{escape(_gates(metrics))}</td>"
        f"<td>{escape(str(metrics.get('timeframe')))}</td>"
        f"<td>{escape(str(metrics.get('family')))}</td>"
        f"<td>{escape(_shape(metrics))}</td>"
        f"<td><code>{escape(json.dumps(metrics.get('params'), sort_keys=True))}</code></td>"
        f"<td>{float(metrics.get('max_drawdown') or 0) * 100:.2f}%</td>"
        f"<td>{escape(' / '.join(str(fold.get('closed_trades')) for fold in metrics.get('folds') or []))}</td>"
        f"<td>{escape(str(m1.get('unresolved', 'not run')))}</td>"
        f"<td>{escape(_score(qualified['score']) if qualified else 'none')}</td>"
        f"<td>{escape(count)}</td>"
        "</tr>"
    )


def _best_table(title: str, rows: str) -> str:
    return (
        f"<h2>{escape(title)}</h2>"
        "<table><tr><th>Slice</th><th>Best score</th><th>Months scored</th><th>Gates</th><th>Timeframe</th><th>Family</th><th>Exit</th>"
        "<th>Parameters</th><th>Max drawdown</th><th>Trades per fold</th><th>M1 unresolved</th><th>Best qualified</th>"
        "<th>Scored / tried</th></tr>"
        f"{rows}</table>"
    )


def _number(value, digits: int = 2) -> str:
    return "" if value is None else f"{float(value):.{digits}f}"


VALIDATION_WORDS = {"PASSED": "passed", "FAILED": "failed validation", "NOT_ENOUGH_TRADES": "not enough trades to judge"}


def _day(stamp) -> str:
    return str(stamp or "")[:10]


def _validation_cell(row: dict) -> str:
    """Validation score and result of one shortlisted model. A model that did not pass is marked and never trades."""
    status = row.get("validation_status")
    if status is None:
        return "<td>not run</td>"
    word = VALIDATION_WORDS.get(status, str(status))
    css = "ok" if status == "PASSED" else "bad"
    score = _score(row.get("validation_score")) or "no score"
    detail = f"{escape(str(row.get('validation_months', '')))} months up, {escape(str(row.get('validation_trades', '')))} trades"
    return f"<td><span class='{css}'>{escape(word)}</span> {escape(score)}<br>{detail}</td>"


def _shortlist_table(rows: list[dict], validation: dict | None = None) -> str:
    """Checks the search itself does not run: cost stress, the 2011-2016 replay, the luck benchmark and the validation score."""
    if not rows:
        return (
            "<p class='note'>The checks have not been run for this ledger. "
            "<code>python -m atlas report refresh --data data/snapshot --once</code> runs them.</p>"
        )
    validation = validation or {}
    body = []
    for row in rows:
        if row.get("checks_pending"):
            # A model that only just took the lead: validated at once, slow checks on the next full pass.
            checks = "<td>pending</td><td>pending</td><td>pending</td>"
        else:
            luck = "above" if row.get("above_noise_best") else "not above"
            stress = "passes" if row.get("stress_pass_1_5x") else "fails"
            history = row.get("history_score_2011_2016")
            checks = (
                f"<td>{escape(_number(row.get('sharpe_per_month')))} against {escape(_number(row.get('noise_best_sharpe')))}: {luck}</td>"
                f"<td>{escape(_score(row.get('score_at_1_5x_costs')))}: {stress}</td>"
                f"<td>{escape(_score(history))} ({escape(str(row.get('history_folds_positive', '')))} of 3 windows up)</td>"
            )
        body.append(
            "<tr>"
            f"<td>{escape(slice_label(row.get('slice')))}</td>"
            f"<td>{escape(_score(row.get('score')))}</td>"
            f"{_validation_cell(row)}"
            f"<td>{escape(str(row.get('timeframe')))} {escape(str(row.get('family')))}</td>"
            f"<td>{escape(str(row.get('positive_months', '')))}</td>"
            f"<td>{escape(str(row.get('scored_in_slice', '')))}</td>"
            f"{checks}"
            "</tr>"
        )
    window = ""
    if validation:
        window = (
            f"<p class='note'>Validation score: the same score on {escape(_day(validation.get('window_start')))} to {escape(_day(validation.get('window_end')))}, "
            "years the search never reads. A model is validated once, as soon as it becomes the best of its slice. "
            f"Models validated so far: {escape(str(validation.get('validated_so_far', 0)))}. The more that are validated and chosen among, the less a pass means.</p>"
        )
    return (
        f"{window}"
        "<table><tr><th>Slice</th><th>Score (2017&ndash;2023)</th><th>Validation score (2024 on)</th><th>Book</th><th>Months up</th><th>Scored tries in slice</th>"
        "<th>Monthly Sharpe against the best of that many no-edge books</th><th>Score at 1.5x costs</th>"
        "<th>Same book on 2011&ndash;2016</th></tr>"
        f"{''.join(body)}</table>"
    )


ORIGIN_WORDS = {"backlog": "written list", "model": "local AI model", "sampler": "sampler", "refine": "program refining the closest ideas", "crosspair": "same settings on another pair", "predictor": "prediction model"}


def _book_headline(book: dict) -> str:
    """The one number at the top: what everything that passed earns together, at the risk the fall rule allows."""
    if not book:
        return "<p class='note'>The book has not been computed yet. <code>python -m atlas report book</code> computes it.</p>"
    figure = book.get("book")
    if figure:
        sized, base = figure["sized_risk"], figure["base_risk"]
        count = len(book.get("members") or [])
        unseen = book.get("validation")
        later = "2024 onward: not run yet." if not unseen else f"2024 onward, the years it was not built on: <b>{_pct(unseen.get('monthly'), 2)}</b> a month, worst fall {float(unseen.get('max_drawdown', 0)) * 100:.1f}%."
        return (
            f"<div class='headline'><div class='big'>{_pct(sized['monthly'], 2)}</div><div><b>Book return per month at sized risk</b>, 2011&ndash;2023, after costs. "
            f"{count} member{'' if count == 1 else 's'}. Risk {sized['risk_per_trade'] * 100:.2f}% a trade, worst fall {sized['max_drawdown'] * 100:.1f}%, "
            f"{sized['trades_per_month']:.1f} trades a month, {sized['r_per_month']:+.2f}R a month. At 0.25% risk: {_pct(base['monthly'])} a month.<br>{later}</div></div>"
        )
    headline = (
        "<div class='headline'><div class='big'>0.00%</div><div><b>Book return per month at sized risk.</b> "
        "The book is empty: no idea has passed the screen yet, so nothing may be traded.</div></div>"
    )
    as_if = book.get("closest_as_if_a_book")
    if as_if and as_if.get("sized_risk"):
        sized, base = as_if["sized_risk"], as_if["base_risk"]
        headline += (
            f"<p class='note'>For scale only, and not a book: the {sized['members']} closest ideas run together would have made {_pct(sized['monthly'], 2)} a month on 2011&ndash;2023 "
            f"at {sized['risk_per_trade'] * 100:.2f}% risk a trade (worst fall {sized['max_drawdown'] * 100:.1f}%, {sized['trades_per_month']:.1f} trades a month, {sized['r_per_month']:+.2f}R a month), "
            f"or {_pct(base['monthly'])} a month at 0.25% risk. None of them has passed, and they were picked on these same years, so this overstates what they would do.</p>"
        )
    return headline


def _scoreboard(rows: list) -> str:
    """Which building blocks trade often and still make money on each trade. The target needs both."""
    if not rows:
        return ""
    body = []
    for row in rows:
        best = row.get("best_r_per_month_frequent")
        body.append(
            "<tr>"
            f"<td>{escape(str(row.get('block')))}</td>"
            f"<td>{escape(str(row.get('judged')))}</td>"
            f"<td>{escape(str(row.get('frequent')))}</td>"
            f"<td>{escape(str(row.get('frequent_and_paying')))}</td>"
            f"<td>{'' if best is None else format(best, '+.2f') + 'R'}</td>"
            f"<td>{'' if row.get('best_t') is None else format(row['best_t'], '+.2f')}</td>"
            "</tr>"
        )
    return (
        "<h2>Building blocks</h2>"
        "<p class='note'>For every building block: versions judged, how many of those trade 15 times a month or more, how many of those made money per trade on 2011&ndash;2023, "
        "and the most any such version earned per month in units of risk. Trading often is a description here, not a requirement: "
        "nothing has to trade more than ten times a year. All versions ever judged are counted, including those screened on GBP/USD before it became a support pair.</p>"
        "<table><tr><th>Block</th><th>Versions judged</th><th>Trading 15+ a month</th><th>Of those, profitable per trade</th><th>Best R a month among them</th><th>Best t of any version</th></tr>"
        f"{''.join(body)}</table>"
    )


def _screen_block(screen: dict) -> str:
    """The idea screen: the book, how much has been judged, what passed, and the latest ideas."""
    if not screen or not screen.get("exists"):
        return "<p class='note'>The idea screen has not run yet. <code>python -m atlas research auto</code> starts it.</p>"
    sources = ", ".join(f"{count} from the {ORIGIN_WORDS.get(origin, origin)}" for origin, count in sorted(screen["by_origin"].items())) or "none yet"
    validated = screen.get("validated") or {}
    passed = len({digest for line in screen["passes"] for digest in line.get("passed_hashes") or []} | set(validated))
    summary = (
        f"<p class='note'>Every idea trades all year. There is no separate model per month or per weekday any more. Each idea is tested on three separate periods (2011&ndash;2016, 2017&ndash;2020, 2021&ndash;2023). A variant passes only if it makes money in every period, "
        f"its t is at least the luck hurdle, and it still makes money at 1.5x costs. Variants judged so far: {screen['screened']}. "
        f"Luck hurdle now: t {screen['hurdle']:.2f}. Ideas run by the loop: {screen['ideas']} ({escape(sources)}). <b>Variants that passed: {passed}.</b></p>"
    )
    passes = ""
    if validated:
        rows = []
        for item in sorted(validated.values(), key=lambda item: -(item.get("screen_t") or 0)):
            status = item.get("status")
            css = "ok" if status == "PASSED" else "bad"
            score = _score(item.get("validation_score")) or "no score"
            rows.append(
                "<tr>"
                f"<td>{escape(str(item.get('idea')))}</td>"
                f"<td>{escape(str(item.get('timeframe')))} {escape(str(item.get('family')))}</td>"
                f"<td><code>{escape(json.dumps(item.get('params')))}</code> {escape(json.dumps(item.get('calendar') or {}))}</td>"
                f"<td>{escape(str(item.get('exit')))}</td>"
                f"<td>{escape(_number(item.get('screen_t')))}</td>"
                f"<td>{escape(_pct(item.get('screen_score')))}</td>"
                f"<td><span class='{css}'>{escape(VALIDATION_WORDS.get(status, str(status)))}</span> {escape(score)}<br>{escape(str(item.get('positive_months')))}/{escape(str(item.get('months')))} months up, {escape(str(item.get('closed_trades')))} trades</td>"
                "</tr>"
            )
        passes = (
            "<table><tr><th>Idea</th><th>Signal</th><th>Parameters</th><th>Exit</th><th>t (2011&ndash;2023)</th><th>Return per month (2011&ndash;2023)</th><th>2024 on, never used to pick</th></tr>"
            f"{''.join(rows)}</table>"
        )
    elif passed:
        passes = "<p class='note'>A variant passed the screen and is waiting for its 2024-on check.</p>"
    body = []
    for line in screen["recent"]:
        best = line.get("best_t")
        verdict = "<span class='ok'>passed</span>" if line.get("passed") else "nothing passed"
        body.append(
            "<tr>"
            f"<td>{'' if (line.get('seq') or 0) < 0 else escape(str(line.get('seq')))}</td>"
            f"<td>{escape(ORIGIN_WORDS.get(line.get('origin'), str(line.get('origin'))))}</td>"
            f"<td>{escape(str(line.get('instrument', 'EUR_USD')).replace('_', '/'))}</td>"
            f"<td>{escape(str(line.get('name')))}</td>"
            f"<td>{escape(str(line.get('reason'))[:260])}</td>"
            f"<td>{escape(str(line.get('variants')))}</td>"
            f"<td>{escape(_pct((line.get('best') or {}).get('score')) or 'none')}</td>"
            f"<td>{'none' if best is None else format(best, '+.2f')} against {line.get('luck_hurdle_t', 0):.2f}</td>"
            f"<td>{escape(str(line.get('positive_in_every_period')))}</td>"
            f"<td>{verdict}</td>"
            "</tr>"
        )
    nearest = ""
    if screen.get("closest"):
        rows = []
        for line in screen["closest"]:
            best = line.get("best") or {}
            score = best.get("score")
            yearly = None if score is None else (1.0 + float(score)) ** 12 - 1.0
            periods = " / ".join(_pct(value) or "none" for value in (best.get("periods") or {}).values())
            fall = best.get("max_drawdown")
            rows.append(
                "<tr>"
                f"<td>{escape(str(line.get('root')))}</td>"
                f"<td>{escape(_pct(score))}</td>"
                f"<td>{escape(_pct(yearly, 2))}</td>"
                f"<td>{escape(periods)}</td>"
                f"<td>{'' if fall is None else f'{float(fall) * 100:.1f}%'}</td>"
                f"<td>{'' if best.get('trades_per_month') is None else format(best['trades_per_month'], '.1f')}</td>"
                f"<td>{'' if best.get('per_trade_r') is None else format(best['per_trade_r'], '+.3f') + 'R'}</td>"
                f"<td>{'' if best.get('r_per_month') is None else format(best['r_per_month'], '+.2f') + 'R'}</td>"
                f"<td>{line['best_t']:+.2f} of {screen['hurdle']:.2f}</td>"
                f"<td>{escape(str(best.get('settings', ', '.join(line.get('families') or []))))}</td>"
                "</tr>"
            )
        nearest = (
            "<h2>Closest so far</h2>"
            "<p class='note'>The ideas nearest the bar, with what the best version of each earned on 2011&ndash;2023 after costs. "
            "Returns are with 0.25% of the account risked on each trade; risking more multiplies the return and the falls alike. "
            "None of these has passed unless it is listed above as passed.</p>"
            "<table><tr><th>Idea</th><th>Average return per month</th><th>Per year</th><th>Per month in 2011&ndash;16 / 2017&ndash;20 / 2021&ndash;23</th>"
            "<th>Worst fall</th><th>Trades a month</th><th>Result per trade</th><th>R a month</th><th>Score of the bar needed</th><th>Exact settings</th></tr>"
            f"{''.join(rows)}</table>"
        )
    latest = (
        "<table><tr><th>#</th><th>From</th><th>Pair</th><th>Idea</th><th>Why it might work</th><th>Variants</th><th>Best version: return per month</th><th>Best t against the hurdle</th><th>Up in all three periods</th><th>Result</th></tr>"
        f"{''.join(body) or '<tr><td colspan=10>No idea has been run by the loop yet.</td></tr>'}</table>"
    )
    return _book_headline(screen.get("book") or {}) + summary + passes + nearest + _scoreboard((screen.get("book") or {}).get("scoreboard") or []) + "<h2>Latest ideas</h2>" + latest


def _trial_rows(trials: list[dict]) -> str:
    body = []
    for metrics in trials:
        body.append(
            "<tr>"
            f"<td>{escape(slice_label(metrics.get('slice')))}</td>"
            f"<td>{escape(_score(metrics.get('score')))}</td>"
            f"<td>{escape(_gates(metrics))}</td>"
            f"<td>{escape(str(metrics.get('timeframe')))}</td>"
            f"<td>{escape(str(metrics.get('family')))}</td>"
            f"<td>{escape(_shape(metrics))}</td>"
            f"<td><code>{escape(json.dumps(metrics.get('params'), sort_keys=True))}</code></td>"
            f"<td>{float(metrics.get('max_drawdown') or 0) * 100:.2f}%</td>"
            f"<td>{escape(' / '.join(str(fold.get('closed_trades')) for fold in metrics.get('folds') or []))}</td>"
            f"<td>{escape(str(metrics.get('origin') or ''))}</td>"
            "</tr>"
        )
    return "".join(body)


def render(state: dict, earlier: bool = True) -> str:
    """The page. `earlier=False` shows the idea screen alone; the stopped month-and-weekday search is at /earlier."""
    head = "<tr><th>Slice</th><th>Score</th><th>Gates</th><th>Timeframe</th><th>Family</th><th>Exit</th><th>Parameters</th><th>Max drawdown</th><th>Trades per fold</th><th>From</th></tr>"
    if not state.get("exists"):
        waiting = "This ledger was written under an earlier objective and is not shown." if state.get("foreign") else "No trials yet."
        cards = "<div><b>WAITING</b><span>0</span></div>"
        month_rows = "".join(_best_row(label, None, None) for label in MONTHS)
        day_rows = "".join(_best_row(label, None, None) for label in WEEKDAYS[:5])
        training_note = ""
        qualified_rows = f"<tr><td colspan='10'>{escape(waiting)}</td></tr>"
        recent_rows = qualified_rows
        qualified_count = target = moves = 0
        empty = 0
    else:
        counts = state["counts"]
        verdicts = state["verdicts"]
        qualified_count = int(verdicts.get("QUALIFIED", 0))
        target = int(state["target"])
        moves = int(state["history"])
        empty = int(verdicts.get("INSUFFICIENT_EVIDENCE", 0))
        shown = {
            "COMPLETE": counts.get("COMPLETE", 0),
            "SCORED": int(verdicts.get("QUALIFIED", 0)) + int(verdicts.get("UNQUALIFIED", 0)),
            "NO SCORE": empty,
            "QUALIFIED": qualified_count,
            "AT 0.01+": target,
            "FAILED": counts.get("FAILED", 0),
            "RUNNING": counts.get("RUNNING", 0),
        }
        cards = "".join(f"<div><b>{escape(name)}</b><span>{count}</span></div>" for name, count in shown.items())
        best = state["best"]
        tried = state["tried"]
        training = set(state.get("training") or [])
        active = [f"month:{index}" for index in range(1, 13) if f"month:{index}" in training]
        active += [f"weekday:{index}" for index in range(5) if f"weekday:{index}" in training]
        training_note = "" if not active else "<p class='training-note'>Training now: " + ", ".join(escape(slice_label(key)) for key in active) + "</p>"
        month_rows = "".join(
            _best_row(label, best.get(f"month:{index}"), tried.get(f"month:{index}"), training=f"month:{index}" in training)
            for index, label in enumerate(MONTHS, start=1)
        )
        day_rows = "".join(
            _best_row(label, best.get(f"weekday:{index}"), tried.get(f"weekday:{index}"), training=f"weekday:{index}" in training)
            for index, label in enumerate(WEEKDAYS[:5])
        )
        qualified_rows = _trial_rows(state["qualified"]) or "<tr><td colspan='10'>No candidate has passed every gate. Result so far: NO_QUALIFIED_MODEL.</td></tr>"
        recent_rows = _trial_rows(state["recent"]) or "<tr><td colspan='10'>No scored trial yet.</td></tr>"
    screen_html = f"""<h1>Atlas idea screen</h1>
{_screen_block(state.get("screen") or {})}"""
    if earlier:
        body = f"""{screen_html}
<p class="note"><a href="/">Back to the idea screen alone</a></p>
<h2>Earlier search (stopped 9 December 2026: its early winners did not last)</h2>
<p class="note">One score. It is the compounded net return per eligible month over the 2017&ndash;2023 test windows, from the shared simulator on OANDA bid/ask candles after spread, 0.1 pip slippage and financing. {SCORE_TARGET} is 1% a month. A month book is scored on that month only; a weekday book is scored on every month. Drawdown is recorded on the whole path and gates qualification; it does not stop the book. A model needs {MIN_TRADES_PER_YEAR} closed trades in every test year; a daily model limited to a month or a weekday needs one trade for every seven days it may trade. Below that it has no score and is not listed. Discovery score is not a realized return.</p>
<p class="note"><b>A qualified row is a shortlist entry, not a finding.</b> A month book is judged on seven months, one per test year. Every slice has had hundreds of scored tries, so some books pass every gate by luck. The search does not test for that. The checks below do.</p>
<p class="note">Qualified: {qualified_count}. Qualified at {SCORE_TARGET} or more: {target}. Best-so-far moves recorded: {moves}. Books without a score: {empty}.</p>
<div class="cards">{cards}</div>
<h2>Checks on the best qualified book of each slice</h2>
{_shortlist_table(state.get("shortlist") or [], state.get("validation") or {})}
{training_note}
{_best_table("Best so far by month", month_rows)}
{_best_table("Best so far by weekday", day_rows)}
<h2>Qualified candidates</h2>
<table>{head}{qualified_rows}</table>
<h2>Recent scored trials</h2>
<table>{head}{recent_rows}</table>"""
    else:
        body = f"""{screen_html}
<p class="note">The earlier month-by-month and weekday search is stopped and is not shown here. <a href="/earlier">Its results are kept on a separate page.</a></p>"""
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<title>Atlas idea screen</title>
<style>
body {{ font-family: Segoe UI, sans-serif; margin: 24px; background: #10140f; color: #e7efe4; }}
h1 {{ font-size: 22px; }}
h2 {{ font-size: 18px; margin-top: 28px; }}
.note {{ color: #c6b48a; max-width: 1100px; }}
.cards {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 16px 0; }}
.cards div {{ background: #1c2418; padding: 12px 16px; border-radius: 8px; min-width: 110px; }}
.cards span {{ display: block; font-size: 24px; }}
table {{ width: 100%; border-collapse: collapse; margin-bottom: 12px; font-size: 13px; }}
td, th {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #2c3828; vertical-align: top; }}
code {{ font-size: 12px; }}
a {{ color: #d6e27a; }}
tr.training {{ background: #2a3818; }}
tr.training td:first-child {{ color: #e7f0a8; }}
.now {{ margin-left: 8px; font-size: 11px; letter-spacing: 0.04em; text-transform: uppercase; color: #10140f; background: #d6e27a; border-radius: 4px; padding: 1px 6px; }}
.training-note {{ color: #e7f0a8; }}
.headline {{ display: flex; gap: 18px; align-items: center; background: #1c2418; padding: 14px 18px; border-radius: 8px; max-width: 1100px; margin: 12px 0; }}
.headline .big {{ font-size: 34px; font-weight: 600; white-space: nowrap; }}
.ok {{ color: #10140f; background: #9fd27a; border-radius: 4px; padding: 1px 6px; }}
.bad {{ color: #10140f; background: #d99a7a; border-radius: 4px; padding: 1px 6px; }}
</style></head><body>
{body}</body></html>"""


def summary(ledger_path: Path) -> dict:
    """Machine-readable form of the page for `atlas report discovery`."""
    state = load_state(ledger_path, recent=0)
    if not state.get("exists"):
        return {"ledger": str(ledger_path), "exists": False, "foreign_objective": bool(state.get("foreign"))}
    best = {}
    for key, record in sorted(state["best"].items()):
        scored = record.get(SCOPE_SLICE)
        qualified = record.get(SCOPE_SLICE_QUALIFIED)
        metrics = (scored or {}).get("metrics") or {}
        best[key] = {
            "score": None if scored is None else scored["score"],
            "qualified": bool(metrics.get("qualified")),
            "candidate_hash": metrics.get("candidate_hash"),
            "timeframe": metrics.get("timeframe"),
            "family": metrics.get("family"),
            "best_qualified_score": None if qualified is None else qualified["score"],
            "best_qualified_hash": None if qualified is None else (qualified.get("metrics") or {}).get("candidate_hash"),
        }
    return {
        "ledger": str(ledger_path),
        "exists": True,
        "objective": state["meta"].get("objective"),
        "cost_model": state["meta"].get("cost_model"),
        "counts": state["counts"],
        "verdicts": state["verdicts"],
        "qualified_at_target": state["target"],
        "best_so_far": best,
    }


def serve(ledger_path: Path, port: int = 8765) -> None:
    ledger_path = Path(ledger_path)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            page = render(load_state(ledger_path), earlier=self.path.rstrip("/").endswith("/earlier")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"discovery report at http://127.0.0.1:{port} reading {ledger_path}", flush=True)
    server.serve_forever()
