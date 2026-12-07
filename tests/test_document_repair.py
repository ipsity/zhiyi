import json
from unittest.mock import Mock

import httpx
import openai
import pytest
from pdf2zh_next.translator.document_checkpoint import DocumentCheckpoint
from pdf2zh_next.translator.document_checkpoint import batch_reply
from pdf2zh_next.translator.document_checkpoint import batch_reply_diagnostics
from pdf2zh_next.translator.document_checkpoint import batch_reply_with_diagnostics
from pdf2zh_next.translator.model_budget import SINGLE_INPUT
from pdf2zh_next.translator.model_budget import ModelBudget
from pdf2zh_next.translator.model_budget import compact_protected_reply_prompt
from pdf2zh_next.translator.model_budget import estimate_tokens
from pdf2zh_next.translator.model_budget import protected_repair
from pdf2zh_next.translator.model_budget import protected_repair_batch
from pdf2zh_next.translator.model_budget import restore_protected_batch
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter
from test_translation_concurrency import _make_translator


def batch(size):
    rows = [{"id": i, "input": f"Paragraph {i}"} for i in range(size)]
    return "## Here is the input:\n\n" + json.dumps(rows)


def test_batch_reply_diagnostics_classify_truncation_and_bad_rows():
    diagnostics = batch_reply_diagnostics(
        batch(4),
        '[{"id":0,"output":"译文"},{"id":1,"output":" "},'
        '{"id":1,"output":"重复"},{"id":8,"output":"额外"},{"id":2,"output":"未完',
    )
    assert diagnostics == {
        "batch_json_parse_errors": 1,
        "batch_partial_json_recoveries": 1,
        "batch_missing_items": 2,
        "batch_duplicate_items": 1,
        "batch_empty_outputs": 1,
        "batch_unexpected_items": 1,
    }


def test_batch_reply_diagnostics_classify_invalid_json_without_recovery():
    diagnostics = batch_reply_diagnostics(batch(2), "not json")
    assert diagnostics["batch_json_parse_errors"] == 1
    assert diagnostics["batch_partial_json_recoveries"] == 0
    assert diagnostics["batch_missing_items"] == 2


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


def test_truncated_compact_reply_keeps_unique_ids_even_inside_json_mode_envelope():
    normalized, diagnostic = batch_reply_with_diagnostics(
        batch(4),
        '{"translations":[[2,"含有 ] 的内容"],[0,"A"],[1,"B"],'
        '{"id":1,"output":"重复"},[8,"额外"],[3,"未完',
    )
    assert [item["output"] for item in json.loads(normalized)] == [
        "A",
        None,
        "含有 ] 的内容",
        None,
    ]
    assert diagnostic == {
        "batch_json_parse_errors": 1,
        "batch_partial_json_recoveries": 1,
        "batch_missing_items": 1,
        "batch_duplicate_items": 1,
        "batch_empty_outputs": 0,
        "batch_unexpected_items": 1,
    }


@pytest.mark.parametrize("complete_item", [True, False])
@pytest.mark.parametrize("failure", ["socket", "generation_timeout"])
def test_document_stream_recovers_only_complete_items_after_disconnect(
    monkeypatch, complete_item, failure
):
    translator = _make_translator()
    translator._document_streaming = True

    class InterruptedStream(httpx.SyncByteStream):
        def __iter__(self):
            item = '{"id":0,"output":"有效译文"},' if complete_item else ""
            frame = {
                "choices": [{"delta": {"content": f'[{item}{{"id":1,"output":"未完'}}],
            }
            yield f"data: {json.dumps(frame)}\n\n".encode()
            if failure == "socket":
                raise httpx.ReadError("socket closed mid-response")
            payload = {
                "error": {"type": "gateway_timeout", "message": "Generation timed out"}
            }
            yield f"data: {json.dumps(payload)}\n\n".encode()

    def send(_client, request, **kwargs):
        assert kwargs["stream"] and json.loads(request.content)["stream"] is True
        return httpx.Response(
            200,
            request=request,
            headers={"Content-Type": "text/event-stream"},
            stream=InterruptedStream(),
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    permit, _ = translator.admission.try_start()
    with translator.client:
        status, text, _, truncated, _, _ = translator.document_request(
            batch(2), 12, 512, True, permit
        )
    stats = translator.admission.snapshot()
    assert stats["failed_attempts"] == 1
    error_kind = (
        "network_read_error" if failure == "socket" else "stream_generation_timeout"
    )
    assert stats["request_errors"][error_kind] == 1
    assert stats["stream_first_frame_p50_ms"] is not None
    if complete_item:
        assert status == "ok" and truncated
        assert [row["output"] for row in json.loads(text)] == ["有效译文", None]
        assert stats["stream_partial_recoveries"] == 1
    else:
        assert status == ("transient" if failure == "socket" else "context")
        assert not text
        assert stats["stream_partial_recoveries"] == 0


def test_document_stream_retries_rejected_usage_option_and_accepts_json(monkeypatch):
    translator = _make_translator()
    translator._document_streaming = True
    requests = []

    def send(_client, request, **_):
        body = json.loads(request.content)
        requests.append(body)
        if "stream_options" in body:
            return httpx.Response(
                400,
                request=request,
                json={
                    "error": {
                        "message": "stream_options not supported",
                        "param": "stream_options",
                    }
                },
            )
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '[{"id":0,"output":"译文"}]'},
                    }
                ],
                "usage": {
                    "total_tokens": 22,
                    "prompt_tokens": 15,
                    "completion_tokens": 7,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    with translator.client:
        first, _ = translator.admission.try_start()
        assert translator.document_request(batch(1), 5, 512, True, first)[0] == "option"
        second, _ = translator.admission.try_start()
        status, text, _, truncated, _, _ = translator.document_request(
            batch(1), 5, 512, True, second
        )
    assert status == "ok" and not truncated
    assert json.loads(text)[0]["output"] == "译文"
    assert all(request["stream"] for request in requests)
    assert "stream_options" not in requests[-1]
    assert translator.admission.snapshot()["api_usage"] == {
        "prompt_tokens": 15,
        "reasoning_tokens": 0,
        "responses_with_prompt_usage": 1,
        "responses_with_reasoning_usage": 1,
    }


def test_protected_batch_keeps_context_and_layout_per_paragraph():
    budget = ModelBudget(4096, 3072, "conservative")
    first, second = [
        protected_repair(
            f"Translate the document into Chinese.\nSection: {section}"
            + SINGLE_INPUT
            + text,
            budget,
        )
        for section, text in (
            ("Optics", "before {v0} after"),
            ("Signals", "start <style id='3'>inside</style> end"),
        )
    ]
    prompts = [first[0], second[0]]
    count, request, output_limit = protected_repair_batch(prompts, budget)
    assert count == 2
    assert request.count("Translate the document into Chinese.") == 1
    assert '"0":"Section: Optics"' in request and '"1":"Section: Signals"' in request
    assert "{v0}" not in request and "<style id='3'>" not in request
    assert estimate_tokens(request) + output_limit + 96 <= budget.context_tokens
    longer = [
        protected_repair(
            "Translate into Chinese." + SINGLE_INPUT + ("before {v0} " + "after " * 38),
            budget,
        )[0]
    ] * 2
    assert (
        protected_repair_batch(longer, ModelBudget(1024, 256, "conservative")) is None
    )

    marker = "## Here is the input:\n\n"
    compact = compact_protected_reply_prompt(request, json_mode=True)
    assert 'Example: {"translations":[[0,"你好"]]}' in compact
    assert compact.split(marker, 1)[1] == request.split(marker, 1)[1]
    assert '"0":"Section: Optics"' in compact and '"1":"Section: Signals"' in compact
    items = json.loads(request.split(marker, 1)[1])
    reply = json.dumps(
        [
            {"id": item["id"], "output": "前" if item["span"] == 0 else "后"}
            for item in reversed(items)
            if item["paragraph"] == 0 or item["span"] == 0
        ]
    )
    assert restore_protected_batch(
        request, [first[2], second[2]], json.loads(batch_reply(request, reply))
    ) == ["前 {v0} 后", None]


@pytest.mark.parametrize("problem", [None, "missing", "duplicate", "invented_marker"])
def test_protected_repair_preserves_original_markup(monkeypatch, problem):
    translator = _make_translator()
    translator.model_budget = ModelBudget(4096, 3072, "conservative")
    source = "Before {v0}  <style id='1'>inside</style> after {v2}."
    prompt = "Translate into Chinese." + SINGLE_INPUT + source
    [(repair, output, layout)] = translator.document_repair_parts(prompt, attempt=0)
    assert layout is not None

    def send(_client, request, **_kwargs):
        wire = json.loads(request.content)["messages"][0]["content"]
        spans = json.loads(wire.split("## Here is the input:\n\n", 1)[1])
        assert [row["input"] for row in spans] == ["Before", "inside", "after"]
        assert all(token not in wire for token in ("{v0}", "{v2}", "<style id='1'>"))
        rows = [
            {"id": row["id"], "output": translated}
            for row, translated in zip(spans, ("之前", "里面", "之后"), strict=True)
        ]
        if problem == "missing":
            rows.pop()
        elif problem == "duplicate":
            rows.append(rows[0])
        elif problem == "invented_marker":
            rows[0]["output"] += "{v9}"
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(rows[::-1])},
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    permit, _ = translator.admission.try_start()
    with translator.client:
        status, text, _, truncated, _, _ = translator.document_request(
            repair, 12, output, False, permit, repair_layout=layout
        )
    assert status == "ok"
    assert not truncated
    if problem:
        assert not text
        assert translator.admission.snapshot()["request_errors"] == {
            "invalid_protected_repair": 1
        }
    else:
        assert text == "之前 {v0}  <style id='1'>里面</style> 之后 {v2}."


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
    assert gate.limit == 5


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


def test_partial_batch_after_transient_failures_is_replayed_after_restart(
    tmp_path, monkeypatch
):
    tr = _make_translator(adaptive=True)
    db = tmp_path / "run.sqlite"
    tr.checkpoint = DocumentCheckpoint(db)
    timeout = openai.APITimeoutError(
        request=httpx.Request("POST", "https://test.invalid")
    )
    response = Mock(
        usage=None,
        choices=[
            Mock(
                finish_reason="stop", message=Mock(content='[{"id":0,"output":"译文"}]')
            )
        ],
    )
    send = Mock(side_effect=[timeout, timeout, timeout, response])
    monkeypatch.setattr(tr.client.chat.completions, "create", send)
    monkeypatch.setattr(tr.admission, "wait_for_retry", Mock())
    for _ in range(2):
        reply = tr.llm_translate(batch(3), True, {"request_json_mode": True})
        assert [x["output"] for x in json.loads(reply)] == ["译文", None, None]
        tr.checkpoint = DocumentCheckpoint(db)
    assert send.call_count == 4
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


def test_checkpoint_remembers_placeholder_repairs_only_for_matching_context(tmp_path):
    path = tmp_path / "checkpoint.sqlite"
    checkpoint = DocumentCheckpoint(path)
    checkpoint.save_placeholder_repairs(["context-a/0/1"])
    checkpoint.save_paragraphs([("context-a/0/2", "已完成的译文", False)])

    resumed = DocumentCheckpoint(path)
    keys = ["context-a/0/1", "context-a/0/2", "context-b/0/1"]
    assert resumed.load_paragraphs(keys) == [
        (None, True),
        (("已完成的译文", False), False),
        (None, False),
    ]
    resumed.save_paragraphs([("context-a/0/1", "恢复了公式的译文", True)])
    assert checkpoint.load_paragraphs(keys[:1]) == [(("恢复了公式的译文", True), False)]


def test_reconcile_uses_stable_id_and_actual_request_item_after_regrouping(tmp_path):
    checkpoint = DocumentCheckpoint(tmp_path / "run.sqlite")
    prompt = batch(2)
    checkpoint.translate(
        prompt,
        True,
        lambda _: '[{"id":0,"output":"无效"},{"id":1,"output":"保留"}]',
        lambda _: None,
    )
    report = tmp_path / "tracking.json"
    report.write_text(
        json.dumps(
            {
                "page": [
                    {
                        "paragraph": [
                            {
                                "paragraph_id": "8/14",
                                "multi_paragraph_index": 1,
                                "multi_paragraph_id": 9,
                                "output": "无效",
                                "llm_translate_trackers": [
                                    {
                                        "input": prompt,
                                        "request_id": 12,
                                        "request_item_id": 0,
                                        "placeholder_full_match": False,
                                    }
                                ],
                            }
                        ]
                    }
                ],
                "cross_page": [],
                "cross_column": [],
            }
        ),
        encoding="utf-8",
    )
    assert checkpoint.reconcile(report) == (1, ["8/14"])
    assert [row["output"] for row in json.loads(checkpoint.read_batch(prompt)[0])] == [
        None,
        "保留",
    ]
