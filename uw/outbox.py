"""Transactional outbox: send the underwriter's decision to the origination system, exactly once.

Why: "save the review" and "tell the origination system" are two systems. A crash between them
loses the decision (the dual-write problem). So:
  1. ONE database transaction writes the review AND an outbox message.
  2. A sender delivers pending messages, retrying with backoff, and marks them sent only on success.
  3. Every message has a unique id; the receiver ignores ids it has already processed (idempotent),
     so a retry after a lost acknowledgement does no harm.
  4. After MAX_ATTEMPTS failures a message becomes "dead": a person must look at it.

In production the sender would publish to Kafka/a queue (often via CDC, e.g. Debezium).
Only publish() would change.

    py -m uw.outbox --status
    py -m uw.outbox --send                 # fake origination system that fails half the time
    py -m uw.outbox --send --fail-rate 0
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import uuid
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "results" / "underwriting.db"
ORIGINATION_DB = ROOT / "results" / "origination.db"
TOPIC = "underwriting.decisions"
MAX_ATTEMPTS = 5
BASE_BACKOFF_SECONDS = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY, case_id TEXT, run_dir TEXT, version INTEGER,
    reviewer TEXT, decision TEXT, record TEXT, created_at TEXT,
    UNIQUE (run_dir, version));
CREATE TABLE IF NOT EXISTS outbox (
    msg_id TEXT PRIMARY KEY, topic TEXT, case_id TEXT, payload TEXT,
    status TEXT DEFAULT 'pending',            -- pending | sent | dead
    attempts INTEGER DEFAULT 0, next_attempt_at TEXT, last_error TEXT,
    created_at TEXT, sent_at TEXT);
"""


def _now() -> datetime:
    return datetime.now()


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def next_version(con: sqlite3.Connection, run_dir: Path) -> int:
    row = con.execute("SELECT MAX(version) FROM reviews WHERE run_dir = ?", (str(run_dir),)).fetchone()
    return (row[0] or 0) + 1


def record_review(con: sqlite3.Connection, run_dir: Path, case_id: str, record: dict) -> str:
    """Write the review and its outbox message in ONE transaction. Returns the message id."""
    msg_id = str(uuid.uuid4())
    payload = {"msg_id": msg_id, "case_id": case_id, "review_version": record["version"],
               "decision": record["decision"], "reason": record["reason"],
               "reviewer": record["reviewer"], "decided_at": record["time"]}
    now = _now().isoformat(timespec="seconds")
    with con:   # commits both inserts, or neither
        con.execute("INSERT INTO reviews (case_id, run_dir, version, reviewer, decision, record, created_at)"
                    " VALUES (?,?,?,?,?,?,?)", (case_id, str(run_dir), record["version"], record["reviewer"],
                                               record["decision"], json.dumps(record), now))
        con.execute("INSERT INTO outbox (msg_id, topic, case_id, payload, next_attempt_at, created_at)"
                    " VALUES (?,?,?,?,?,?)", (msg_id, TOPIC, case_id, json.dumps(payload), now, now))
    return msg_id


# ------------------------------------------------------------------ fake origination system
class FakeOrigination:
    """Stands in for the bank's loan system. Fails at random; ignores duplicate message ids."""

    def __init__(self, path: Path = ORIGINATION_DB, fail_rate: float = 0.5,
                 lost_ack_rate: float = 0.0, seed: int | None = None):
        self.con = sqlite3.connect(path)
        self.con.execute("CREATE TABLE IF NOT EXISTS received (msg_id TEXT PRIMARY KEY, case_id TEXT,"
                         " decision TEXT, received_at TEXT)")
        self.fail_rate, self.lost_ack_rate = fail_rate, lost_ack_rate
        self.rng = random.Random(seed)

    def receive(self, payload: dict) -> str:
        if self.rng.random() < self.fail_rate:
            raise ConnectionError("origination system unavailable (simulated)")
        with self.con:
            cur = self.con.execute("INSERT OR IGNORE INTO received VALUES (?,?,?,?)",
                                   (payload["msg_id"], payload["case_id"], payload["decision"],
                                    _now().isoformat(timespec="seconds")))
        result = "accepted" if cur.rowcount else "duplicate ignored"
        if self.rng.random() < self.lost_ack_rate:   # processed, but our side never hears back
            raise TimeoutError("acknowledgement lost (simulated)")
        return result

    def count(self) -> int:
        return self.con.execute("SELECT COUNT(*) FROM received").fetchone()[0]


# ------------------------------------------------------------------ sender
def deliver(con: sqlite3.Connection, publish, now: datetime | None = None) -> list[dict]:
    """Try every message that is due once. publish(payload) must raise on failure."""
    now = now or _now()
    due = con.execute("SELECT * FROM outbox WHERE status = 'pending' AND next_attempt_at <= ?"
                      " ORDER BY created_at", (now.isoformat(timespec="seconds"),)).fetchall()
    log = []
    for m in due:
        attempts = m["attempts"] + 1
        try:
            result = publish(json.loads(m["payload"]))
            with con:
                con.execute("UPDATE outbox SET status='sent', attempts=?, sent_at=?, last_error=NULL"
                            " WHERE msg_id=?", (attempts, now.isoformat(timespec="seconds"), m["msg_id"]))
            log.append({"msg_id": m["msg_id"], "case_id": m["case_id"], "attempt": attempts, "result": result})
        except Exception as e:  # noqa: BLE001 - any failure means "try again later"
            dead = attempts >= MAX_ATTEMPTS
            wait = BASE_BACKOFF_SECONDS * 2 ** (attempts - 1)          # 2, 4, 8, 16 s
            with con:
                con.execute("UPDATE outbox SET status=?, attempts=?, last_error=?, next_attempt_at=?"
                            " WHERE msg_id=?", ("dead" if dead else "pending", attempts, str(e),
                                                (now + timedelta(seconds=wait)).isoformat(timespec="seconds"),
                                                m["msg_id"]))
            log.append({"msg_id": m["msg_id"], "case_id": m["case_id"], "attempt": attempts,
                        "result": ("DEAD, needs a person: " if dead else f"failed, retry in {wait}s: ") + str(e)})
    return log


def status(con: sqlite3.Connection, case_id: str | None = None) -> list[dict]:
    sql = "SELECT msg_id, case_id, status, attempts, last_error, created_at, sent_at FROM outbox"
    rows = con.execute(sql + (" WHERE case_id = ?" if case_id else "") + " ORDER BY created_at DESC",
                       (case_id,) if case_id else ()).fetchall()
    return [dict(r) for r in rows]


def main(argv=None) -> None:
    import time
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--send", action="store_true", help="deliver until nothing is pending")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fail-rate", type=float, default=0.5)
    ap.add_argument("--lost-ack-rate", type=float, default=0.2)
    args = ap.parse_args(argv)
    con = connect()
    if args.send:
        origination = FakeOrigination(fail_rate=args.fail_rate, lost_ack_rate=args.lost_ack_rate)
        while True:
            for entry in deliver(con, origination.receive):
                print(f"{entry['case_id']} msg {entry['msg_id'][:8]} attempt {entry['attempt']}: {entry['result']}")
            pending = con.execute("SELECT MIN(next_attempt_at) FROM outbox WHERE status='pending'").fetchone()[0]
            if not pending:
                break
            time.sleep(max(0.0, (datetime.fromisoformat(pending) - _now()).total_seconds()) + 0.1)
        print(f"Origination system holds {origination.count()} decision(s), no duplicates.")
    for r in status(con):
        print(f"{r['case_id']:8} {r['msg_id'][:8]} {r['status']:8} attempts={r['attempts']}"
              + (f"  last error: {r['last_error']}" if r["last_error"] else ""))


if __name__ == "__main__":
    main()
