import json
from unittest.mock import Mock

import httpx
import openai
import pytest
from pdf2zh_next.translator.document_checkpoint import DocumentCheckpoint
from pdf2zh_next.translator.document_checkpoint import batch_reply
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter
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


def test_truncated_batch_keeps_only_complete_rows():
    value = batch_reply(
        batch(3),
        '```json\n[{"id":0,"output":"含有 ] 和 , 的译文"},{"id":1,"output":"未完成',
    )
    assert [r["output"] for r in json.loads(value)] == [
        "含有 ] 和 , 的译文",
        None,
        None,
    ]


def test_adaptive_batch_resends_only_missing_ids(monkeypatch, tmp_path):
    translator = _make_translator(
        adaptive=True, checkpoint=tmp_path / "adaptive.sqlite"
    )
    sent = []
    marker = "## Here is the input:\n\n"

    def send(_client, request, **_kwargs):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        ids = [item["id"] for item in json.loads(prompt.split(marker, 1)[1])]
        sent.append(ids)
        complete = ids if len(sent) > 1 else ids[:2]
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [
                    {
                        "finish_reason": "stop" if len(sent) > 1 else "length",
                        "message": {
                            "content": json.dumps(
                                [
                                    {"id": index, "output": f"译文 {index}"}
                                    for index in complete
                                ]
                            )
                        },
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    with translator.client:
        reply = translator.llm_translate(
            batch(4),
            True,
            {
                "request_json_mode": True,
                "adaptive_batch": True,
                "paragraph_token_count": 80,
                "output_token_budget": (400, 800),
            },
        )
    assert sent == [[0, 1, 2, 3], [2, 3]]
    assert [row["output"] for row in json.loads(reply)] == [
        f"译文 {index}" for index in range(4)
    ]
    assert translator.batch_sizing.target is not None
    metrics = translator.admission.snapshot()
    assert metrics["accepted_source_tokens"] == 80
    assert metrics["effective_requests"] == 2
    assert metrics["completion_tokens"] != metrics["accepted_source_tokens"]


def test_truncated_completion_keeps_valid_batch_rows_but_rejects_single(
    monkeypatch, tmp_path
):
    tr = _make_translator(adaptive=True, checkpoint=tmp_path / "run.sqlite")

    def send(_client, request, **_kwargs):
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "content": '[{"id":0,"output":"完整"},{"id":1,"output":"未完'
                        },
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    with tr.client:
        reply = tr.llm_translate(batch(2), True, {"request_json_mode": True})
        assert [r["output"] for r in json.loads(reply)] == ["完整", None]
        with pytest.raises(ValueError, match="截断"):
            tr.llm_translate("missing paragraph", True)
    assert tr.admission.snapshot()["truncated_responses"] == 2


@pytest.mark.parametrize("with_checkpoint", [False, True])
def test_aimd_growth_requires_usable_translation(
    monkeypatch, tmp_path, with_checkpoint
):
    gate = AdaptiveLimiter(32)
    translator = _make_translator(
        admission=gate, checkpoint=tmp_path / "run.sqlite" if with_checkpoint else None
    )
    gate.dispatch_state(waiting=1, running=0)
    replies = iter(
        [("length", None), ("stop", "invalid batch")] * 2
        + [("stop", "译文")] * 3
        + [("length", '[{"id":0,"output":"有效译文"},')]
    )

    def send(_client, request, **_kwargs):
        finish, content = next(replies)
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [{"finish_reason": finish, "message": {"content": content}}]
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    params = {"request_json_mode": True}
    with translator.client:
        for size in range(1, 5):
            translator.llm_translate(batch(size), True, params)
        assert gate.snapshot()["effective_requests"] == 0
        assert gate.limit == 4
        for index in range(3):
            translator.llm_translate(f"Source paragraph {index}", True)
        assert gate.limit == 4
        reply = translator.llm_translate(batch(5), True, params)

    assert [row["output"] for row in json.loads(reply)] == ["有效译文"] + [None] * 4
    assert gate.snapshot()["effective_requests"] == 4
    assert gate.limit == 6


def test_resume_retries_only_empty_batches_when_disabling_thinking(tmp_path):
    checkpoint = DocumentCheckpoint(tmp_path / "run.sqlite")
    limits = (800, 1200, 4096)
    assert checkpoint.batch_limits(limits) == limits
    report = Mock()
    checkpoint.translate(batch(2), True, Mock(return_value="[]"), report)
    partial = checkpoint.translate(
        batch(3), True, Mock(return_value='[{"id":0,"output":"译文"}]'), report
    )
    checkpoint.translate("one paragraph", False, Mock(return_value="单段译文"), report)

    checkpoint.invalidate_empty_thinking_batches()
    assert not checkpoint.has_reply(batch(2))
    fetch = Mock(return_value="[]")
    checkpoint.translate(batch(2), True, fetch, report)
    fetch.assert_called_once_with(True)
    fetch.reset_mock()
    assert checkpoint.translate(batch(3), True, fetch, report) == partial
    assert checkpoint.translate("one paragraph", False, fetch, report) == "单段译文"
    assert checkpoint.batch_limits((950, 1300, 4096)) == limits

    checkpoint.invalidate_empty_thinking_batches()
    checkpoint.translate(batch(2), True, fetch, report)
    fetch.assert_not_called()


def test_resume_pins_batch_plan_and_adopts_no_merge_for_legacy_replies(tmp_path):
    saved = DocumentCheckpoint(tmp_path / "saved.sqlite")
    assert saved.batch_limits((800, 1200, 4096)) == (800, 1200, 4096)
    assert DocumentCheckpoint(saved.path).batch_limits((950, 1300, 4096)) == (
        800,
        1200,
        4096,
    )

    legacy = DocumentCheckpoint(tmp_path / "legacy.sqlite")
    legacy.translate("a", False, Mock(return_value="成功"), lambda _: None)
    assert legacy.batch_limits((800, 1200, 4096)) is None
    assert DocumentCheckpoint(legacy.path).batch_limits((950, 1300, 4096)) is None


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
    monkeypatch.setattr(tr.admission, "wait_for_retry", Mock())
    for _ in range(2):
        reply = tr.llm_translate(batch(3), True, {"request_json_mode": True})
        assert [x["output"] for x in json.loads(reply)] == [None] * 3
        tr.checkpoint = DocumentCheckpoint(db)
    assert fail.call_count == 3
    tr.client.close()


def test_isolated_timeouts_do_not_reduce_initial_concurrency():
    gate = AdaptiveLimiter(8)
    for wave in range(10):
        x, y = gate.acquire(), gate.acquire()
        gate.release(x, status=None if wave % 5 == 0 else 200)
        gate.release(y, status=200)
        assert gate.limit == 4


def test_repair_reuses_the_successful_sibling(tmp_path):
    db = DocumentCheckpoint(tmp_path / "run.sqlite")
    prompt = batch(2)
    first = '[{"id":0,"output":"成功"},{"id":1,"output":"占位符丢失"}]'
    fractions = []
    db.translate(prompt, True, Mock(return_value=first), fractions.append)
    rows = [
        {
            "multi_paragraph_index": i,
            "multi_paragraph_id": 0,
            "output": output,
            "llm_translate_trackers": [
                {"input": prompt, "placeholder_full_match": i == 0}
            ],
        }
        for i, output in enumerate(("成功", "占位符丢失"))
    ]
    report = tmp_path / "tracking.json"
    report.write_text(
        json.dumps(
            {"page": [{"paragraph": rows}], "cross_page": [], "cross_column": []}
        ),
        encoding="utf-8",
    )
    assert db.reconcile(report) == (2, ["page/0/0/1"])
    repeat_api = Mock()
    resumed = DocumentCheckpoint(db.path).translate(
        prompt, True, repeat_api, fractions.append
    )
    repeat_api.assert_not_called()
    assert [item["output"] for item in json.loads(resumed)] == ["成功", None]
    assert fractions == [1]
