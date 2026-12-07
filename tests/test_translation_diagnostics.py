import asyncio
import json

import httpx
import pytest
from app.services import translation_service
from app.services.settings_service import ApiSettings
from app.services.translation_service import _paragraph_diagnostics
from app.ui.diagnostics import format_error_counts
from pdf2zh_next.translator.rate_limiter.adaptive import AdaptiveLimiter
from pdf2zh_next.translator.translator_impl.openai import TranslationHTTPClient


def test_paragraph_diagnostics_distinguish_quality_and_placeholder_failures(tmp_path):
    report = {
        "page": [
            {
                "paragraph": [
                    {
                        "paragraph_id": "p1",
                        "output": "译文",
                        "llm_translate_trackers": [
                            {
                                "fallback_to_translate": True,
                                "placeholder_full_match": False,
                                "error_message": "Translation result is too long or too short.",
                            }
                        ],
                    },
                    {
                        "paragraph_id": "p2",
                        "output": "公式译文",
                        "llm_translate_trackers": [
                            {
                                "fallback_to_translate": True,
                                "placeholder_full_match": False,
                                "error_message": "placeholder mismatch",
                            }
                        ],
                    },
                    {
                        "paragraph_id": "p3",
                        "output": "正常译文",
                        "llm_translate_trackers": [
                            {
                                "fallback_to_translate": False,
                                "placeholder_full_match": True,
                                "error_message": "",
                            }
                        ],
                    },
                ]
            }
        ],
        "cross_page": [],
        "cross_column": [],
    }
    path = tmp_path / "tracking.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert _paragraph_diagnostics(path) == {
        "fallback_paragraphs": 2,
        "quality_rejections": 1,
        "placeholder_failures": 2,
        "paragraph_translation_errors": 2,
        "paragraph_errors": {"abnormal_length": 1, "placeholder_mismatch": 1},
    }


@pytest.mark.parametrize(
    ("status", "body", "kind"),
    [
        (429, {"code": "insufficient_quota"}, "quota_exhausted"),
        (429, {"message": "Requests per minute"}, "request_rate_limit"),
        (
            429,
            {
                "message": "Rate limit exceeded. Limit type: requests. Current limit: 20, Remaining: 0."
            },
            "request_rate_limit",
        ),
        (429, {"type": "tokens_per_minute"}, "token_rate_limit"),
        (429, {"code": "concurrency_limit_exceeded"}, "concurrency_limit"),
        (429, {"code": "rate_limit_exceeded"}, "rate_limit_unspecified"),
        (400, {"code": "context_length_exceeded"}, "context_length_exceeded"),
        (401, {}, "authentication_failed"),
        (403, {}, "permission_denied"),
        (404, {}, "endpoint_or_model_not_found"),
        (503, {}, "server_error"),
    ],
)
def test_http_errors_are_counted_once(monkeypatch, status, body, kind):
    def send(_client, request, **_options):
        return httpx.Response(
            status, request=request, json={"error": body}, headers={"retry-after": "4"}
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    admission = AdaptiveLimiter()
    with TranslationHTTPClient(admission) as client:
        assert client.post("https://test.invalid/v1").status_code == status
    stats = admission.snapshot()
    assert stats["request_errors"] == {kind: 1}
    assert stats["http_error_statuses"] == {status: 1}
    assert stats["last_request_error"]["retry_after_seconds"] == 4
    assert stats["in_flight"] == 0


def test_transport_timeout_type_is_retained_without_error_text(monkeypatch):
    def send(_client, request, **_options):
        raise httpx.ReadTimeout("private response content", request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    admission = AdaptiveLimiter()
    with TranslationHTTPClient(admission) as client, pytest.raises(httpx.ReadTimeout):
        client.get("https://test.invalid/v1")
    stats = admission.snapshot()
    assert stats["request_errors"] == {"read_timeout": 1}
    assert stats["http_error_statuses"] == {}
    assert "private response content" not in json.dumps(stats)


def test_error_metrics_are_available_during_run_and_after_failure(
    monkeypatch, tmp_path
):
    source = tmp_path / "input.pdf"
    source.write_bytes(b"test PDF")
    output = tmp_path / "output"
    report = output / "input.translation-stats.json"

    async def stream(_settings, _path):
        yield {
            "type": "request_activity",
            "request_errors": {"server_error": 1},
            "http_error_statuses": {503: 1},
        }
        live = json.loads(report.read_text(encoding="utf-8"))
        assert live["status"] == "running"
        assert live["passes"][0]["http_error_statuses"] == {"503": 1}
        yield {"type": "error", "error_type": "BabeldocError", "error": "key-secret"}

    monkeypatch.setattr(
        translation_service,
        "_checkpoint_and_layout_key",
        lambda *_: (tmp_path / "checkpoint.db", "same-pdf"),
    )
    monkeypatch.setattr(translation_service, "do_translate_async_stream", stream)

    async def run():
        events = [
            event
            async for event in translation_service.TranslationService().translate(
                [source],
                output,
                ApiSettings("https://test.invalid/v1", "key-secret", "test"),
            )
        ]
        assert events[-1]["type"] == "error"

    asyncio.run(run())
    text = report.read_text(encoding="utf-8")
    stats = json.loads(text)
    assert stats["status"] == "error"
    assert stats["task_errors"] == {"document_engine_error": 1}
    assert "HTTP 503  1" in format_error_counts(stats)
    assert "key-secret" not in text
