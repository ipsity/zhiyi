import asyncio
import json
import re
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from threading import Lock
from threading import Thread

import pymupdf
import pytest
from app.services import translation_service as desktop
from app.services.settings_service import ApiSettings
from babeldoc import _rust_il
from babeldoc.const import CACHE_FOLDER
from pdf2zh_next.translator.model_budget import SINGLE_INPUT

_BATCH_INPUT = "## Here is the input:\n\n"


def test_document_queue_repairs_and_resumes_actual_pdf(tmp_path, monkeypatch):
    if getattr(_rust_il, "ZHIYI_PAGE_BATCHING", 0) < 10:
        pytest.skip("Requires the patched BabelDOC scheduler wheel")
    if not (
        CACHE_FOLDER / "models/doclayout_yolo_docstructbench_imgsz1024.onnx"
    ).is_file():
        pytest.skip("Requires the local BabelDOC layout model")

    source = tmp_path / "scheduler.pdf"
    with pymupdf.open() as pdf:
        for page in range(12):
            sheet = pdf.new_page()
            sheet.insert_text(
                (66, 70), f"Section {page + 1}. Experimental Results", fontsize=17
            )
            for paragraph in range(3):
                text = (
                    f"Study group P{page:02d}A{paragraph} reports the following observations. "
                    + "The experiment compares the predicted value with measurements "
                    "obtained from the controlled sample under different conditions. "
                    * 8
                )
                y = 115 + paragraph * 200
                assert (
                    sheet.insert_textbox((66, y, 534, y + 185), text, fontsize=11) >= 0
                )
        pdf.save(source)

    lock = Lock()
    starts = []
    completions = []
    names = Counter()
    removed = []
    batches_started = 0
    singles_started = 0
    truncated = False

    def translated(text):
        labels = re.findall(r"P\d{2}A\d|\{v\d+\}|<style[^>]*>|</style>", text)
        return (
            "译文："
            + "实验结果与理论预测一致。" * max(1, len(text) // 90)
            + " ".join(labels)
        )

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal batches_started, singles_started, truncated
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][-1]["content"]
            batch = _BATCH_INPUT in prompt
            items = json.loads(prompt.split(_BATCH_INPUT, 1)[1]) if batch else []
            source_text = prompt.split(SINGLE_INPUT, 1)[-1]
            kind = "batch" if batch else "single" if SINGLE_INPUT in prompt else "probe"
            with lock:
                if batch:
                    batches_started += 1
                if kind == "single":
                    singles_started += 1
                sequence = batches_started if batch else singles_started
                request = len(starts)
                starts.append((request, kind, prompt, time.monotonic()))
                cut = batch and sequence > 3 and len(items) >= 3 and not truncated
                truncated |= cut
            status, headers = 200, {}
            if batch and sequence in (1, 2):
                status = 429 if sequence == 1 else 503
                if status == 429:
                    headers["Retry-After"] = "0.6"
                time.sleep(0.15)
                result = {"error": {"message": "simulated transient response"}}
            else:
                time.sleep(0.24 if batch else 0.05)
                if batch:
                    if sequence == 3:
                        with lock:
                            removed.append(items[0]["input"])
                        items = items[1:]
                    if cut:
                        items = items[:-2]
                    text = json.dumps(
                        [
                            {"id": item["id"], "output": translated(item["input"])}
                            for item in items
                        ]
                    )
                elif kind == "single":
                    text = "" if sequence == 1 else translated(source_text)
                else:
                    text = '{"status":"ok"}'
                with lock:
                    for item in items:
                        names[item["input"]] += 1
                result = {
                    "choices": [
                        {
                            "finish_reason": "length" if cut else "stop",
                            "message": {"content": text},
                        }
                    ]
                }
            data = json.dumps(result).encode()
            with lock:
                completions.append((request, status, time.monotonic()))
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, _format, *_args):
            pass

    async def run(api, name):
        events = [
            event
            async for event in desktop.TranslationService().translate(
                [source], tmp_path / name, api
            )
        ]
        assert events[-1]["type"] == "finish", events[-1]
        assert events[-1]["pending"] == 0
        assert (
            sum(
                event.get("stage") == "Translate Paragraphs"
                and event["type"] == "progress_start"
                for event in events
            )
            == 1
        )
        for path in (
            events[-1]["translate_result"].mono_pdf_path,
            events[-1]["translate_result"].dual_pdf_path,
        ):
            with pymupdf.open(path) as output:
                assert len(output) == 12
                assert "译文" in "".join(page.get_text() for page in output)
        return events[-1]["stats"]["passes"][0]

    monkeypatch.setattr(desktop, "_checkpoint_path", lambda *_: tmp_path / "run.sqlite")
    contexts = {"ignore_cache": True}
    translation_settings = desktop.TranslationSettings
    monkeypatch.setattr(
        desktop,
        "TranslationSettings",
        lambda **kw: translation_settings(**kw, **contexts),
    )
    reports = []
    reconcile = desktop.DocumentCheckpoint.reconcile

    def inspect_report(checkpoint, path, **options):
        reports.append(json.loads(path.read_text(encoding="utf-8")))
        return reconcile(checkpoint, path, **options)

    monkeypatch.setattr(desktop.DocumentCheckpoint, "reconcile", inspect_report)
    monkeypatch.setenv("ZHIYI_MODEL_CONTEXT_TOKENS", "2300")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api = ApiSettings(
            f"http://127.0.0.1:{server.server_port}/v1", "test", "test-model"
        )
        metrics = asyncio.run(run(api, "first"))
        assert metrics["http_429"] == metrics["http_5xx"] == 1
        assert metrics["retries"] == 3
        assert metrics["peak_in_flight"] > 4
        assert metrics["http_admission_wait_seconds"] == 0
        assert metrics["truncated_batches"] == 1
        rows = [
            item
            for groups in reports[0].values()
            for group in groups
            for item in group["paragraph"]
            if item.get("paragraph_id")
        ]
        assert len({item["paragraph_id"] for item in rows}) == len(rows)
        assert any(
            attempt.get("request_item_id", item["multi_paragraph_index"])
            != item["multi_paragraph_index"]
            for item in rows
            for attempt in item["llm_translate_trackers"]
        )
        repaired = [prompt for _, kind, prompt, _ in starts if kind == "single"]
        assert len(removed) == 1 and len(repaired) == 2
        assert all(removed[0].split()[2] in prompt for prompt in repaired)
        assert set(names.values()) == {1}
        indexed = {request: (kind, prompt, at) for request, kind, prompt, at in starts}
        limited = next((req, at) for req, status, at in completions if status == 429)
        unavailable = next(
            (req, at) for req, status, at in completions if status == 503
        )
        after_cooldown = [
            at for _, kind, _, at in starts if kind != "probe" and at > limited[1]
        ]
        assert min(after_cooldown) - limited[1] >= 0.58
        assert any(
            at < unavailable[1] + 1 and prompt != indexed[unavailable[0]][1]
            for _, kind, prompt, at in starts
            if kind == "batch" and at > unavailable[1]
        )
        original_count = len(starts)
        resumed = asyncio.run(run(api, "resumed"))
        assert resumed["dispatch_admissions"] == 0
        assert len(starts) == original_count
        contexts["custom_system_prompt"] = (
            "Translate the paper using a different editorial style."
        )
        changed = asyncio.run(run(api, "changed-context"))
        assert changed["dispatch_admissions"] > 0
        assert any(
            contexts["custom_system_prompt"] in prompt
            for _, _, prompt, _ in starts[original_count:]
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
