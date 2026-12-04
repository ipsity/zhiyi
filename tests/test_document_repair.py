import json
from unittest.mock import Mock

import httpx
import openai

from pdf2zh_next.translator.document_checkpoint import DocumentCheckpoint, batch_reply
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter
from pdf2zh_next.translator.translator_impl.openai import _network_seconds
from test_translation_concurrency import _make_translator


def batch(size):
    rows = [{"id": i, "input": f"Paragraph {i}"} for i in range(size)]
    return "## Here is the input:\n\n" + json.dumps(rows)


def test_partial_response_retains_unique_nonempty_items():
    value = batch_reply(
        batch(4),
        '[{"id":2,"output":"C"},{"id":0,"output":"A"},'
        '{"id":1,"output":"B"},{"id":1,"output":"B2"},{"id":3,"output":" "}]',
    )
    assert [r["output"] for r in json.loads(value)] == ["A", None, "C", None]


def test_failed_batch_is_replayed_as_fallback_after_restart(tmp_path, monkeypatch):
    tr = _make_translator(adaptive=True)
    db = tmp_path / "run.sqlite"
    tr.checkpoint = DocumentCheckpoint(db)
    fail = Mock(
        side_effect=openai.APITimeoutError(
            request=httpx.Request("POST", "https://test.invalid")
        )
    )
    monkeypatch.setattr(tr.client.chat.completions, "create", fail)
    for _ in range(2):
        reply = tr.llm_translate(batch(3), True, {"request_json_mode": True})
        assert [x["output"] for x in json.loads(reply)] == [None] * 3
        tr.checkpoint = DocumentCheckpoint(db)
    assert fail.call_count == 1
    tr.client.close()


def test_one_timeout_with_successes_does_not_serialize():
    gate = AdaptiveLimiter(8)
    for _ in range(10):
        x, y = gate.acquire(), gate.acquire()
        gate.release(x, status=None)
        gate.release(y, status=200)
        assert gate.limit >= 2


def test_queue_delay_does_not_spend_retry_budget(monkeypatch):
    tr = _make_translator()
    times = iter([0, 1100, 1110, 1120])
    # The admission wait consumes 1100 wall-clock seconds. Only the transport
    # attempt contributes to the retry decision.
    from pdf2zh_next.translator.translator_impl import openai as impl

    clock = Mock(monotonic=lambda: next(times))
    monkeypatch.setattr(impl, "time", clock)

    def fail_then_succeed():
        if not clock.sleep.called:
            clock.monotonic()
            clock.monotonic()
            _network_seconds.set(10)
            raise openai.APITimeoutError(
                request=httpx.Request("POST", "https://test.invalid")
            )
        return "ok"

    assert tr._call_with_retry(fail_then_succeed) == "ok"
    tr.client.close()
