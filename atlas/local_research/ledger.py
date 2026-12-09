"""SQLite experiment ledger. One writer. Stale RUNNING trials are recoverable.

Resume refuses a different evaluator version, spec version, config hash,
dataset hash, discovery objective or cost model. Results scored under different
rules are never mixed in one file.

A ledger pinned to an objective also keeps best-so-far records. A record moves
only when a later trial scores strictly higher under the same objective and the
same cost model. Every move is appended to a history table.

The live ledger must sit on a local disk. A path on Google Drive is refused.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from atlas.atlas_core.version import EVALUATOR_VERSION, SPEC_VERSION

UTC = timezone.utc

SCOPE_SLICE = "slice"
SCOPE_SLICE_QUALIFIED = "slice_qualified"
LINEAGE = "lineage"
LINEAGE_QUALIFIED = "lineage_qualified"

_DRIVE_PARTS = {"mydrive", "my drive", "google drive", "googledrive", "shareddrives", "shared drives"}


class IncompatibleResume(RuntimeError):
    pass


class LedgerLocationError(RuntimeError):
    pass


def assert_local_ledger_path(path) -> None:
    """Refuse a ledger on Google Drive. Colab keeps its own results and publishes copies."""
    target = Path(path)
    text = target.as_posix().lower()
    parts = {part.lower() for part in target.parts}
    if text.startswith("/content/drive") or "/content/drive/" in text or parts & _DRIVE_PARTS:
        raise LedgerLocationError(f"refusing to open a live SQLite ledger on Google Drive: {target}")


def lineage_scope(timeframe: str, family: str, qualified: bool = False) -> str:
    """Best-so-far scope of one (timeframe, family) lineage inside a slice."""
    return f"{LINEAGE_QUALIFIED if qualified else LINEAGE}:{timeframe}:{family}"


class Ledger:
    def __init__(
        self,
        path,
        *,
        evaluator_version: str,
        config_hash: str,
        data_hash: str,
        seed: int,
        objective: str | None = None,
        cost_model: str | None = None,
    ):
        assert_local_ledger_path(path)
        self.path = path
        self.conn = sqlite3.connect(path, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        # The identity check runs before any other table is touched, so a
        # ledger written under other rules is left exactly as it was.
        self._check_or_store(evaluator_version, config_hash, data_hash, seed, objective, cost_model)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trials (
                candidate_hash TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                parent_hash TEXT,
                family TEXT,
                params_json TEXT,
                fold_metrics_json TEXT,
                failure_reason TEXT,
                runtime_sec REAL,
                heartbeat_utc TEXT,
                leaderboard TEXT,
                seed INTEGER,
                slice_key TEXT,
                timeframe TEXT,
                origin TEXT,
                score REAL,
                verdict TEXT,
                qualified INTEGER
            )
            """
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS trials_by_slice ON trials(slice_key, timeframe, family)")
        # The report page counts and ranks on these alone, without reading the stored payloads,
        # so it stays quick when an overnight run has written a very large ledger.
        self.conn.execute("CREATE INDEX IF NOT EXISTS trials_by_status ON trials(status, verdict)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS trials_scored_by_slice ON trials(status, slice_key, score)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS trials_qualified ON trials(status, qualified, score)")
        # The page marks the slice the search touched last.
        self.conn.execute("CREATE INDEX IF NOT EXISTS trials_by_heartbeat ON trials(heartbeat_utc, slice_key)")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS best_so_far (
                slice_key TEXT NOT NULL,
                scope TEXT NOT NULL,
                candidate_hash TEXT NOT NULL,
                score REAL NOT NULL,
                objective TEXT NOT NULL,
                cost_model TEXT NOT NULL,
                updated_utc TEXT NOT NULL,
                PRIMARY KEY (slice_key, scope)
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS best_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                slice_key TEXT NOT NULL,
                scope TEXT NOT NULL,
                candidate_hash TEXT NOT NULL,
                score REAL NOT NULL,
                previous_hash TEXT,
                previous_score REAL,
                objective TEXT NOT NULL,
                cost_model TEXT NOT NULL,
                utc TEXT NOT NULL
            )
            """
        )

    def _check_or_store(self, evaluator_version, config_hash, data_hash, seed, objective, cost_model):
        expected = {
            "evaluator_version": evaluator_version,
            "config_hash": config_hash,
            "data_hash": data_hash,
            "seed": str(seed),
            "spec_version": SPEC_VERSION,
        }
        if objective is not None:
            expected["objective"] = objective
        if cost_model is not None:
            expected["cost_model"] = cost_model
        existing = {row[0]: row[1] for row in self.conn.execute("SELECT key, value FROM meta")}
        if not existing:
            for key, value in expected.items():
                self.conn.execute("INSERT INTO meta(key, value) VALUES (?, ?)", (key, value))
            existing = dict(expected)
        else:
            for key, value in expected.items():
                if existing.get(key) != value:
                    raise IncompatibleResume(f"{key} mismatch; refusing to mix results")
        self.objective = existing.get("objective")
        self.cost_model = existing.get("cost_model")

    def close(self):
        self.conn.close()

    # ----- meta ---------------------------------------------------------

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return default if row is None else row[0]

    def set_state(self, key: str, value: str) -> None:
        """Search progress markers. Identity keys cannot be rewritten."""
        if key in {"evaluator_version", "config_hash", "data_hash", "seed", "spec_version", "objective", "cost_model"}:
            raise IncompatibleResume(f"{key} is part of the ledger identity")
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )

    # ----- trials -------------------------------------------------------

    def has(self, candidate_hash: str) -> bool:
        row = self.conn.execute("SELECT status FROM trials WHERE candidate_hash=?", (candidate_hash,)).fetchone()
        return row is not None and row[0] == "COMPLETE"

    def known(self, candidate_hash: str) -> bool:
        """True when the trial finished or failed. A deterministic failure is not retried forever."""
        row = self.conn.execute("SELECT status FROM trials WHERE candidate_hash=?", (candidate_hash,)).fetchone()
        return row is not None and row[0] in ("COMPLETE", "FAILED")

    def known_hashes(self) -> set[str]:
        return {row[0] for row in self.conn.execute("SELECT candidate_hash FROM trials WHERE status IN ('COMPLETE', 'FAILED')")}

    def start(
        self,
        candidate_hash: str,
        family: str,
        params: dict,
        parent: str | None,
        leaderboard: str,
        seed: int,
        *,
        slice_key: str | None = None,
        timeframe: str | None = None,
        origin: str | None = None,
    ):
        now = datetime.now(UTC).isoformat()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.execute(
                """
                INSERT INTO trials(candidate_hash, status, parent_hash, family, params_json, heartbeat_utc, leaderboard, seed, slice_key, timeframe, origin)
                VALUES (?, 'RUNNING', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(candidate_hash) DO UPDATE SET
                    status='RUNNING', heartbeat_utc=excluded.heartbeat_utc, failure_reason=NULL
                """,
                (candidate_hash, parent, family, json.dumps(params, sort_keys=True), now, leaderboard, seed, slice_key, timeframe, origin),
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def heartbeat(self, candidate_hash: str):
        now = datetime.now(UTC).isoformat()
        self.conn.execute("UPDATE trials SET heartbeat_utc=? WHERE candidate_hash=?", (now, candidate_hash))

    def complete(self, candidate_hash: str, metrics: dict, runtime_sec: float):
        """Store a finished trial. A payload scored under another objective or cost model is refused."""
        if self.objective is not None and metrics.get("objective", self.objective) != self.objective:
            raise IncompatibleResume("trial was scored under a different objective")
        if self.cost_model is not None and metrics.get("cost_model", self.cost_model) != self.cost_model:
            raise IncompatibleResume("trial was scored under a different cost model")
        score = metrics.get("score")
        self.conn.execute(
            "UPDATE trials SET status='COMPLETE', fold_metrics_json=?, runtime_sec=?, heartbeat_utc=?, score=?, verdict=?, qualified=? WHERE candidate_hash=?",
            (
                json.dumps(metrics),
                runtime_sec,
                datetime.now(UTC).isoformat(),
                None if score is None else float(score),
                metrics.get("status"),
                1 if metrics.get("qualified") else 0,
                candidate_hash,
            ),
        )

    def fail(self, candidate_hash: str, reason: str):
        self.conn.execute(
            "UPDATE trials SET status='FAILED', failure_reason=?, heartbeat_utc=? WHERE candidate_hash=?",
            (reason, datetime.now(UTC).isoformat(), candidate_hash),
        )

    def recover_stale(self, stale_after: timedelta) -> int:
        cutoff = (datetime.now(UTC) - stale_after).isoformat()
        cursor = self.conn.execute(
            "UPDATE trials SET status='INTERRUPTED', failure_reason='stale_running' WHERE status='RUNNING' AND heartbeat_utc < ?",
            (cutoff,),
        )
        return cursor.rowcount

    def counts(self) -> dict:
        rows = self.conn.execute("SELECT status, COUNT(*) FROM trials GROUP BY status").fetchall()
        found = {status: count for status, count in rows}
        for name in ("COMPLETE", "FAILED", "RUNNING", "INTERRUPTED"):
            found.setdefault(name, 0)
        return found

    def completed_hashes(self) -> set[str]:
        return {row[0] for row in self.conn.execute("SELECT candidate_hash FROM trials WHERE status='COMPLETE'")}

    def payload(self, candidate_hash: str) -> dict | None:
        row = self.conn.execute("SELECT fold_metrics_json FROM trials WHERE candidate_hash=? AND status='COMPLETE'", (candidate_hash,)).fetchone()
        return None if row is None or not row[0] else json.loads(row[0])

    def rows(self, leaderboard: str | None = None) -> list[dict]:
        if leaderboard:
            query = self.conn.execute("SELECT candidate_hash, status, family, fold_metrics_json, leaderboard FROM trials WHERE leaderboard=?", (leaderboard,))
        else:
            query = self.conn.execute("SELECT candidate_hash, status, family, fold_metrics_json, leaderboard FROM trials")
        output = []
        for candidate_hash, status, family, metrics, board in query:
            output.append(
                {
                    "candidate_hash": candidate_hash,
                    "status": status,
                    "family": family,
                    "metrics": json.loads(metrics) if metrics else None,
                    "leaderboard": board,
                }
            )
        return output

    # ----- best so far --------------------------------------------------

    def _require_pinned(self) -> None:
        if self.objective is None or self.cost_model is None:
            raise IncompatibleResume("this ledger is not pinned to a discovery objective and cost model")

    def best(self, slice_key: str, scope: str = SCOPE_SLICE) -> dict | None:
        row = self.conn.execute(
            "SELECT candidate_hash, score, objective, cost_model, updated_utc FROM best_so_far WHERE slice_key=? AND scope=?",
            (slice_key, scope),
        ).fetchone()
        if row is None:
            return None
        return {"slice_key": slice_key, "scope": scope, "candidate_hash": row[0], "score": row[1], "objective": row[2], "cost_model": row[3], "updated_utc": row[4]}

    def offer_best(self, slice_key: str, scope: str, candidate_hash: str, score: float | None) -> bool:
        """Move a best-so-far record only if `score` strictly beats the incumbent.

        The incumbent must have been scored under this ledger's objective and
        cost model; anything else is refused instead of compared. A trial with
        no score (too little evidence) can never hold a record.
        """
        self._require_pinned()
        if score is None:
            return False
        score = float(score)
        if score != score:
            return False
        now = datetime.now(UTC).isoformat()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute(
                "SELECT candidate_hash, score, objective, cost_model FROM best_so_far WHERE slice_key=? AND scope=?",
                (slice_key, scope),
            ).fetchone()
            if row is not None and (row[2] != self.objective or row[3] != self.cost_model):
                raise IncompatibleResume("best-so-far record was scored under different rules")
            if row is not None and not score > float(row[1]):
                self.conn.execute("COMMIT")
                return False
            self.conn.execute(
                """
                INSERT INTO best_so_far(slice_key, scope, candidate_hash, score, objective, cost_model, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(slice_key, scope) DO UPDATE SET
                    candidate_hash=excluded.candidate_hash, score=excluded.score, updated_utc=excluded.updated_utc
                """,
                (slice_key, scope, candidate_hash, score, self.objective, self.cost_model, now),
            )
            self.conn.execute(
                """
                INSERT INTO best_history(slice_key, scope, candidate_hash, score, previous_hash, previous_score, objective, cost_model, utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (slice_key, scope, candidate_hash, score, None if row is None else row[0], None if row is None else row[1], self.objective, self.cost_model, now),
            )
            self.conn.execute("COMMIT")
            return True
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def record_scored(self, payload: dict) -> dict:
        """Offer a completed trial to every record it can hold. Returns which ones moved."""
        score = payload.get("score")
        slice_key = payload["slice"]
        candidate_hash = payload["candidate_hash"]
        moved = {
            "slice": self.offer_best(slice_key, SCOPE_SLICE, candidate_hash, score),
            "lineage": self.offer_best(slice_key, lineage_scope(payload["timeframe"], payload["family"]), candidate_hash, score),
            "slice_qualified": False,
            "lineage_qualified": False,
        }
        if payload.get("qualified"):
            moved["slice_qualified"] = self.offer_best(slice_key, SCOPE_SLICE_QUALIFIED, candidate_hash, score)
            moved["lineage_qualified"] = self.offer_best(
                slice_key, lineage_scope(payload["timeframe"], payload["family"], qualified=True), candidate_hash, score
            )
        return moved

    def best_rows(self, scopes: tuple[str, ...] = (SCOPE_SLICE, SCOPE_SLICE_QUALIFIED)) -> list[dict]:
        marks = ",".join("?" for _ in scopes)
        query = self.conn.execute(
            f"""
            SELECT b.slice_key, b.scope, b.candidate_hash, b.score, b.updated_utc, t.fold_metrics_json
            FROM best_so_far b LEFT JOIN trials t ON t.candidate_hash = b.candidate_hash
            WHERE b.scope IN ({marks}) ORDER BY b.slice_key, b.scope
            """,
            scopes,
        )
        return [
            {"slice_key": row[0], "scope": row[1], "candidate_hash": row[2], "score": row[3], "updated_utc": row[4], "metrics": json.loads(row[5]) if row[5] else None}
            for row in query
        ]

    def seeds(self, slice_key: str) -> list[dict]:
        """Lineage incumbents of a slice, best first.

        These are the only parents the search may mutate. Each one was scored
        under this ledger's objective and cost model and holds a best-so-far
        record, so an unscored book, an empty book, or a trial from an older
        objective can never be a seed.
        """
        self._require_pinned()
        query = self.conn.execute(
            """
            SELECT b.scope, b.candidate_hash, b.score, t.fold_metrics_json, t.qualified
            FROM best_so_far b JOIN trials t ON t.candidate_hash = b.candidate_hash
            WHERE b.slice_key=? AND (b.scope LIKE 'lineage:%' OR b.scope LIKE 'lineage_qualified:%')
              AND b.objective=? AND b.cost_model=? AND t.status='COMPLETE' AND t.score IS NOT NULL
            ORDER BY b.score DESC, b.candidate_hash, b.scope
            """,
            (slice_key, self.objective, self.cost_model),
        )
        seeds = []
        seen = set()
        for scope, candidate_hash, score, metrics, qualified in query:
            if candidate_hash in seen:
                continue
            seen.add(candidate_hash)
            seeds.append(
                {
                    "scope": scope,
                    "candidate_hash": candidate_hash,
                    "score": float(score),
                    "qualified": bool(qualified),
                    "metrics": json.loads(metrics),
                }
            )
        return seeds


def assert_evaluator(version: str) -> None:
    if version != EVALUATOR_VERSION:
        raise IncompatibleResume(f"evaluator {version} != {EVALUATOR_VERSION}")
