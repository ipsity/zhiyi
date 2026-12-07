"""Resume a desktop translation and reconcile it with BabelDOC's paragraph tracking."""

import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path


def _complete_array_items(value: str) -> list:
    """Recover the complete prefix of a JSON array cut off mid-response."""
    if wrapper := re.match(r'^\{\s*"translations"\s*:\s*', value):
        value = value[wrapper.end() :]
    if not value.startswith("["):
        return []
    rows = []
    decoder = json.JSONDecoder()
    position = 1
    while True:
        while position < len(value) and value[position].isspace():
            position += 1
        try:
            row, position = decoder.raw_decode(value, position)
        except ValueError:
            return rows
        if not isinstance(row, (dict, list)):
            return rows
        rows.append(row)
        while position < len(value) and value[position].isspace():
            position += 1
        if position == len(value) or value[position] != ",":
            return rows
        position += 1


def _batch_items(prompt):
    return json.loads(prompt.split("## Here is the input:\n\n", 1)[1])


def _parse_batch_reply(reply):
    value = reply.strip() if isinstance(reply, str) else ""
    if value.startswith("```"):
        value = value.split("\n", 1)[-1].removesuffix("```").strip()
    malformed = recovered = False
    try:
        decoded = json.loads(value)
    except ValueError:
        malformed = True
        decoded = _complete_array_items(value)
        recovered = bool(decoded)
    if isinstance(decoded, dict):
        decoded = (
            [decoded]
            if "id" in decoded
            else next(
                (items for items in decoded.values() if isinstance(items, list)), []
            )
        )
    rows = []
    for row in decoded if isinstance(decoded, list) else ():
        if isinstance(row, dict):
            key, output = row.get("id"), row.get("output")
        elif isinstance(row, list) and len(row) == 2:
            key, output = row
        else:
            continue
        if type(key) is int:
            rows.append((key, output))
    return rows, malformed, recovered


def _batch_reply_diagnostics(items, rows, malformed, recovered):
    expected = {item["id"] for item in items}
    counts = Counter(key for key, _ in rows)
    return {
        "batch_json_parse_errors": int(malformed),
        "batch_partial_json_recoveries": int(recovered),
        "batch_missing_items": sum(counts.get(key, 0) == 0 for key in expected),
        "batch_duplicate_items": sum(
            count - 1 for count in counts.values() if count > 1
        ),
        "batch_empty_outputs": sum(
            key in expected and not (isinstance(output, str) and output.strip())
            for key, output in rows
        ),
        "batch_unexpected_items": sum(
            count for key, count in counts.items() if key not in expected
        ),
    }


def batch_reply_diagnostics(prompt, reply):
    """Classify structural batch-response problems without changing recovery."""
    return _batch_reply_diagnostics(_batch_items(prompt), *_parse_batch_reply(reply))


def _render_batch_reply(items, rows):
    # BabelDOC's batch protocol expects one result per input. A null output
    # requests native single-paragraph fallback without discarding valid siblings.
    valid = {}
    counts = Counter()
    for key, output in rows:
        counts[key] += 1
        if isinstance(output, str) and output.strip():
            valid[key] = output
    return json.dumps(
        [
            {
                "id": item["id"],
                "output": valid.get(item["id"]) if counts[item["id"]] == 1 else None,
            }
            for item in items
        ],
        ensure_ascii=False,
    )


def batch_reply(prompt, reply):
    rows, _, _ = _parse_batch_reply(reply)
    return _render_batch_reply(_batch_items(prompt), rows)


def batch_reply_with_diagnostics(prompt, reply):
    items = _batch_items(prompt)
    rows, malformed, recovered = _parse_batch_reply(reply)
    return _render_batch_reply(items, rows), _batch_reply_diagnostics(
        items, rows, malformed, recovered
    )


class DocumentCheckpoint:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, value TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS pending (paragraph_id TEXT PRIMARY KEY)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS paragraphs "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL, fallback INTEGER NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS placeholder_repairs (key TEXT PRIMARY KEY)"
            )

    def connect(self):
        return sqlite3.connect(self.path, timeout=30, isolation_level=None)

    def has_replies(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT 1 FROM replies LIMIT 1").fetchone() is not None

    def invalidate_empty_thinking_batches(self) -> None:
        """Retry batches that cached no translations before thinking was disabled."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            marked = db.execute(
                "INSERT OR IGNORE INTO metadata VALUES "
                "('ustc_deepseek_flash_2_thinking_disabled', '1')"
            )
            if not marked.rowcount:
                return
            rejected = []
            for key, value in db.execute(
                "SELECT key, value FROM replies WHERE value LIKE '[{\"id\":%'"
            ):
                try:
                    rows = json.loads(value)
                except ValueError:
                    continue
                if rows and all(
                    isinstance(row, dict)
                    and row.keys() == {"id", "output"}
                    and type(row["id"]) is int
                    and row["output"] is None
                    for row in rows
                ):
                    rejected.append((key,))
            db.executemany("UPDATE replies SET value=NULL WHERE key=?", rejected)

    def batch_limits(
        self, preferred: tuple[int, int, int] | None
    ) -> tuple[int, int, int] | None:
        """Keep the original grouping when resuming an existing checkpoint."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            saved = db.execute(
                "SELECT value FROM metadata WHERE key='batch_token_limits'"
            ).fetchone()
            if saved:
                limits = json.loads(saved[0])
                return tuple(limits) if limits is not None else None
            if db.execute("SELECT 1 FROM replies LIMIT 1").fetchone():
                preferred = None
            db.execute(
                "INSERT INTO metadata VALUES ('batch_token_limits', ?)",
                (json.dumps(preferred),),
            )
        return preferred

    def batch_policy(self, preferred: dict) -> dict:
        """Pin both the budget and the planner that generated cached prompts."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            saved = db.execute(
                "SELECT value FROM metadata WHERE key='batch_policy'"
            ).fetchone()
            if saved:
                policy = json.loads(saved[0])
                if policy["limits"] is not None:
                    policy["limits"] = tuple(policy["limits"])
                return policy
            previous = db.execute(
                "SELECT value FROM metadata WHERE key='batch_token_limits'"
            ).fetchone()
            if previous:
                limits = json.loads(previous[0])
                preferred = {
                    "version": 1 if limits else 0,
                    "limits": tuple(limits) if limits else None,
                }
            elif db.execute("SELECT 1 FROM replies LIMIT 1").fetchone():
                preferred = {"version": 0, "limits": None}
            db.execute(
                "INSERT INTO metadata VALUES ('batch_policy', ?)",
                (json.dumps(preferred),),
            )
        return preferred

    @staticmethod
    def key(prompt):
        return sha256(prompt.encode()).hexdigest()

    def has_reply(self, prompt):
        with closing(self.connect()) as db:
            return (
                db.execute(
                    "SELECT 1 FROM replies WHERE key=? AND value IS NOT NULL",
                    (self.key(prompt),),
                ).fetchone()
                is not None
            )

    def read_batch(self, prompt):
        with closing(self.connect()) as db:
            return db.execute(
                "SELECT value FROM replies WHERE key=?", (self.key(prompt),)
            ).fetchone()

    def load_paragraphs(self, keys):
        """Read saved translations and pending repair decisions for these cache keys."""
        with closing(self.connect()) as db:
            results = []
            for key in keys:
                text, fallback, repair = db.execute(
                    "WITH lookup(key) AS (VALUES (?)) "
                    "SELECT p.value, p.fallback, r.key IS NOT NULL FROM lookup "
                    "LEFT JOIN paragraphs p USING (key) "
                    "LEFT JOIN placeholder_repairs r USING (key)",
                    (self.key(key),),
                ).fetchone()
                results.append(
                    ((text, bool(fallback)) if text is not None else None, bool(repair))
                )
            return results

    def save_placeholder_repairs(self, keys):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.executemany(
                "INSERT OR IGNORE INTO placeholder_repairs VALUES (?)",
                ((self.key(key),) for key in keys),
            )

    def save_paragraphs(self, rows):
        hashed = [(self.key(key), text, fallback) for key, text, fallback in rows]
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.executemany(
                "INSERT OR REPLACE INTO paragraphs VALUES (?,?,?)",
                hashed,
            )
            db.executemany(
                "DELETE FROM placeholder_repairs WHERE key=?",
                ((key,) for key, _, _ in hashed),
            )

    def translate(self, prompt, batch, fetch, report_fraction):
        key = self.key(prompt)
        with closing(self.connect()) as db:
            saved = db.execute(
                "SELECT value FROM replies WHERE key=?", (key,)
            ).fetchone()
        if saved and saved[0] is not None:
            return saved[0]
        reply = fetch(bool(saved))
        if batch:
            reply = batch_reply(prompt, reply)
            rows = json.loads(reply)
            weights = {
                row["id"]: max(1, len(row.get("input", "")))
                for row in _batch_items(prompt)
            }
            accepted = sum(
                weights[row["id"]] for row in rows if row["output"] is not None
            )
            report_fraction(accepted / sum(weights.values()) if weights else 0)
        elif not isinstance(reply, str) or not reply.strip():
            with closing(self.connect()) as db:
                db.execute("INSERT OR REPLACE INTO replies VALUES (?,NULL)", (key,))
            raise ValueError("翻译服务返回了空段落")
        else:
            report_fraction(1)
        with closing(self.connect()) as db:
            db.execute("INSERT OR REPLACE INTO replies VALUES (?,?)", (key, reply))
        return reply

    def reconcile(self, tracking: Path, *, invalidate_replies=True):
        report = json.loads(tracking.read_text(encoding="utf-8"))
        total = 0
        pending = []
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM pending")
            for kind in ("page", "cross_page", "cross_column"):
                for group_index, group in enumerate(report[kind]):
                    for item in group["paragraph"]:
                        index = item["multi_paragraph_index"]
                        paragraph_id = item.get("paragraph_id")
                        if paragraph_id is None and index is None:
                            continue
                        total += 1
                        attempts = item["llm_translate_trackers"]
                        last = attempts[-1] if attempts else None
                        if (
                            last
                            and (item["output"] or "").strip()
                            and last["placeholder_full_match"]
                        ):
                            continue
                        paragraph_id = paragraph_id or (
                            f"{kind}/{group_index}/{item['multi_paragraph_id']}/{index}"
                        )
                        pending.append(paragraph_id)
                        db.execute("INSERT INTO pending VALUES (?)", (paragraph_id,))
                        if not attempts or not invalidate_replies:
                            continue
                        batch = next(
                            (
                                attempt
                                for attempt in reversed(attempts)
                                if "request_item_id" in attempt
                            ),
                            attempts[0],
                        )
                        batch_key = self.key(batch["input"])
                        request_item_id = batch.get("request_item_id", index)
                        # Reject only this item on replay. Native fallback will
                        # receive it with the original layout and formula context.
                        saved = db.execute(
                            "SELECT value FROM replies WHERE key=?", (batch_key,)
                        ).fetchone()
                        if saved and saved[0]:
                            rows = json.loads(saved[0])
                            for row in rows:
                                if row["id"] == request_item_id:
                                    row["output"] = None
                            db.execute(
                                "UPDATE replies SET value=? WHERE key=?",
                                (json.dumps(rows), batch_key),
                            )
                        if (
                            last["input"] != batch["input"]
                            and "request_item_id" not in last
                        ):
                            db.execute(
                                "INSERT OR REPLACE INTO replies VALUES (?,NULL)",
                                (self.key(last["input"]),),
                            )
        return total, pending
