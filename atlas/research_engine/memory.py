"""Research memory (spec V2.0.8, built as V2.0.16).

One record per hypothesis, kept for good: what was claimed and why, what was
measured, what it was judged to be, and how it relates to earlier hypotheses.
It is a SQLite file written by one process, with every write also appended to
`memory.jsonl` beside it, so the record can be read and rebuilt without SQLite.
Nothing is ever deleted; a status changes, and the change is itself a line.

Statuses:
    proposed            written down, not yet tested
    no_information      no move that can be told from zero
    unstable            the sign of the move differs between the periods
    weaker_than_costs   a consistent move, smaller than the cost of taking it
    wrong_way           the move is the other way in every period, but the opposite does not clear its costs in each
    too_uncertain       positive after costs in every period, but not distinguishable from zero
    too_little_data     too few signals in a period to say anything
    opposite_sign       the move is the other way; the opposite claim was opened as a new hypothesis
    promoted            passed the relationship test; a strategy was built
    failed_screen       its strategy did not pass the screen
    passed_screen       a variant of its strategy passed the screen
    legacy              an idea screened before research memory existed
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from atlas.hashing import content_hash

UTC = timezone.utc
DEFAULT_DIR = Path("research") / "memory"
DB_NAME = "memory.sqlite"
LOG_NAME = "memory.jsonl"
# The kinds of failure the brief asks memory to tell apart, by status.
FAILURE_KIND = {
    "no_information": "no predictive information",
    "unstable": "no predictive information",
    "weaker_than_costs": "excessive execution costs",
    "wrong_way": "the claim was wrong; the opposite is weaker than its costs",
    "too_uncertain": "predictive information too weak to trade",
    "too_little_data": "inadequate sample size",
    "opposite_sign": "the claim was wrong; the opposite was tested",
}


def definition_key(definition: dict) -> str:
    """Identity of exactly what was claimed: the same expression, timeframe, hold, threshold and side."""
    return content_hash(definition)[:24]


class Memory:
    """Hypotheses and findings. `path` is the folder that holds the database and its log."""

    def __init__(self, path: Path = DEFAULT_DIR):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.dir / DB_NAME))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS hypotheses (
                id TEXT PRIMARY KEY, created_utc TEXT NOT NULL, updated_utc TEXT NOT NULL, source TEXT NOT NULL,
                category TEXT, statement TEXT NOT NULL, rationale TEXT, definition_json TEXT NOT NULL,
                definition_key TEXT NOT NULL UNIQUE, skeleton TEXT, timeframe TEXT, hold_minutes INTEGER,
                parent TEXT, relation TEXT NOT NULL, status TEXT NOT NULL, failure_kind TEXT, summary_json TEXT
            );
            CREATE TABLE IF NOT EXISTS findings (
                id INTEGER PRIMARY KEY AUTOINCREMENT, hypothesis_id TEXT NOT NULL, utc TEXT NOT NULL, stage TEXT NOT NULL,
                experiment_id TEXT, candidate_hash TEXT, cost_model TEXT, result_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS findings_by_hypothesis ON findings(hypothesis_id);
            CREATE INDEX IF NOT EXISTS hypotheses_by_skeleton ON hypotheses(skeleton);
            """
        )
        self.conn.commit()

    # ----- writing ------------------------------------------------------------

    def _log(self, record: dict) -> None:
        with (self.dir / LOG_NAME).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"utc": datetime.now(UTC).isoformat(), **record}, sort_keys=True, default=str) + "\n")

    def _next_id(self) -> str:
        row = self.conn.execute("SELECT COUNT(*) FROM hypotheses").fetchone()
        return f"H-{int(row[0]) + 1:06d}"

    def add_hypothesis(self, *, source: str, statement: str, rationale: str, definition: dict, category: str | None = None, skeleton: str | None = None,
                       timeframe: str | None = None, hold_minutes: int | None = None, parent: str | None = None, relation: str = "new",
                       status: str = "proposed", summary: dict | None = None) -> str:
        """Write a hypothesis down. Returns its id; raises KeyError when exactly this claim is already in memory."""
        key = definition_key(definition)
        if self.find(key) is not None:
            raise KeyError(f"already in memory: {key}")
        now = datetime.now(UTC).isoformat()
        identity = self._next_id()
        self.conn.execute(
            "INSERT INTO hypotheses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (identity, now, now, source, category, statement, rationale, json.dumps(definition, sort_keys=True), key, skeleton, timeframe,
             None if hold_minutes is None else int(hold_minutes), parent, relation, status, FAILURE_KIND.get(status), None if summary is None else json.dumps(summary, default=str)),
        )
        self.conn.commit()
        self._log({"event": "hypothesis", "id": identity, "source": source, "category": category, "statement": statement, "rationale": rationale, "definition": definition,
                   "parent": parent, "relation": relation, "status": status, "summary": summary})
        return identity

    def add_finding(self, hypothesis_id: str, stage: str, result: dict, *, experiment_id: str | None = None, candidate_hash: str | None = None, cost_model: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO findings (hypothesis_id, utc, stage, experiment_id, candidate_hash, cost_model, result_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (hypothesis_id, datetime.now(UTC).isoformat(), stage, experiment_id, candidate_hash, cost_model, json.dumps(result, default=str)),
        )
        self.conn.commit()
        self._log({"event": "finding", "hypothesis": hypothesis_id, "stage": stage, "experiment_id": experiment_id, "candidate_hash": candidate_hash, "cost_model": cost_model, "result": result})

    def set_status(self, hypothesis_id: str, status: str, summary: dict | None = None, failure_kind: str | None = None) -> None:
        kind = failure_kind if failure_kind is not None else FAILURE_KIND.get(status)
        self.conn.execute(
            "UPDATE hypotheses SET status=?, failure_kind=?, updated_utc=?, summary_json=COALESCE(?, summary_json) WHERE id=?",
            (status, kind, datetime.now(UTC).isoformat(), None if summary is None else json.dumps(summary, default=str), hypothesis_id),
        )
        self.conn.commit()
        self._log({"event": "status", "hypothesis": hypothesis_id, "status": status, "failure_kind": kind, "summary": summary})

    # ----- reading ------------------------------------------------------------

    @staticmethod
    def _row(row) -> dict:
        record = dict(row)
        record["definition"] = json.loads(record.pop("definition_json"))
        summary = record.pop("summary_json")
        record["summary"] = None if summary is None else json.loads(summary)
        return record

    def find(self, key: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM hypotheses WHERE definition_key=?", (key,)).fetchone()
        return None if row is None else self._row(row)

    def get(self, hypothesis_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM hypotheses WHERE id=?", (hypothesis_id,)).fetchone()
        return None if row is None else self._row(row)

    def knows(self, definition: dict) -> bool:
        return self.find(definition_key(definition)) is not None

    def with_skeleton(self, skeleton: str) -> list:
        """Earlier hypotheses with the same expression shape, other numbers: parameter variations of one another."""
        return [self._row(row) for row in self.conn.execute("SELECT * FROM hypotheses WHERE skeleton=? ORDER BY id", (skeleton,))]

    def hypotheses(self, *, exclude_legacy: bool = True) -> list:
        where = "WHERE status != 'legacy'" if exclude_legacy else ""
        return [self._row(row) for row in self.conn.execute(f"SELECT * FROM hypotheses {where} ORDER BY id")]

    def findings(self, hypothesis_id: str) -> list:
        rows = self.conn.execute("SELECT * FROM findings WHERE hypothesis_id=? ORDER BY id", (hypothesis_id,)).fetchall()
        return [{**{key: row[key] for key in ("utc", "stage", "experiment_id", "candidate_hash", "cost_model")}, "result": json.loads(row["result_json"])} for row in rows]

    def counts(self) -> dict:
        return {row[0]: int(row[1]) for row in self.conn.execute("SELECT status, COUNT(*) FROM hypotheses GROUP BY status")}

    def close(self) -> None:
        self.conn.close()


def import_idea_reports(memory: Memory, screen_dir: Path) -> int:
    """Enter the ideas screened before memory existed, one record each, from the loop's two index files.

    The reports and the indexes stay where they are. An idea already in memory is not entered twice.
    """
    screen_dir = Path(screen_dir)
    added = 0
    for index in sorted(screen_dir.glob("auto_index*.jsonl")):
        for line in index.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            definition = {"kind": "legacy_idea", "index": index.name, "seq": record.get("seq"), "name": record.get("name"), "utc": record.get("utc")}
            if memory.knows(definition):
                continue
            summary = {key: record.get(key) for key in ("origin", "instrument", "families", "variants", "best_t", "best_r", "positive_in_every_period", "passed", "luck_hurdle_t", "report")}
            summary["cost_model"] = "e4de7bde797ec698"
            memory.add_hypothesis(source=f"legacy_{record.get('origin')}", statement=str(record.get("name")), rationale=str(record.get("reason") or ""), definition=definition,
                                  category="legacy", relation="legacy", status="legacy", summary=summary)
            added += 1
    return added
