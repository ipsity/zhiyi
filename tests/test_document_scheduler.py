import asyncio
import json
import re
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from threading import Lock
from threading import Thread
from unittest.mock import Mock

import pymupdf
import pytest
import tiktoken
from app.services import translation_service as desktop
from app.services.settings_service import ApiSettings
from babeldoc.rust_translation_service import RustTranslatorService
from pdf2zh_next.translator.model_budget import SINGLE_INPUT

_BATCH_INPUT = "## Here is the input:\n\n"


@pytest.mark.usefixtures("native_pdf_assets")
def test_protected_repair_layout_crosses_babeldoc_bridge():
    translator = Mock()
    layout = ["before", "{v0}", "after"]
    service = RustTranslatorService(translator)
    assert (
        service.document_request("prompt", repair_layout=layout)
        is translator.document_request.return_value
    )
    translator.document_request.assert_called_once_with("prompt", repair_layout=layout)


@pytest.mark.usefixtures("native_pdf_assets")
def test_placeholder_repair_resumes_without_resending_the_ordinary_batch(
    tmp_path, monkeypatch
):
    source = tmp_path / "formulas.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for index in range(5):
            y = 70 + index * 125
            before = f"Study group R{index} reports a useful measurement at "
            formula = 1 <= index <= 3
            font = "cour" if formula else "helv"
            middle = "x+y" if formula else "the controlled site"
            x = 66 + pymupdf.get_text_length(before, fontname="helv", fontsize=11)
            end = x + pymupdf.get_text_length(middle, fontname=font, fontsize=11)
            page.insert_text((66, y), before, fontsize=11)
            page.insert_text((x, y), middle, fontname=font, fontsize=11)
            page.insert_text((end, y), " under these conditions.", fontsize=11)
            assert (
                page.insert_textbox(
                    (66, y + 3, 535, y + 100),
                    "These observations compare a sequence of controlled conditions with "
                    "the predicted value. All lengths were recorded with the same units "
                    "and compared against the independent observations.",
                    fontsize=11,
                )
                >= 0
            )
        pdf.save(source)

    make_settings = desktop.SettingsModel

    def formula_settings(**kwargs):
        settings = make_settings(**kwargs)
        settings.pdf.formular_font_pattern = "Courier"
        return settings

    monkeypatch.setattr(desktop, "SettingsModel", formula_settings)
    monkeypatch.setattr(desktop, "DEFAULT_CONFIG_DIR", tmp_path / "state")
    request_types = []
    omitted_inputs = []
    retried_inputs = []

    class Handler(BaseHTTPRequestHandler):
        interrupt = True

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][-1]["content"]
            protected = "## Output for this repair" in prompt
            rows = json.loads(prompt.split(_BATCH_INPUT, 1)[1])
            grouped = protected and "paragraph" in rows[0]
            assert (
                "Return only a JSON array of pairs of the form" in prompt
            ) == grouped
            request_types.append(
                "grouped" if grouped else "protected" if protected else "batch"
            )
            if protected:
                assert all(not re.search(r"\{v\d+\}", row["input"]) for row in rows)
            if protected and self.interrupt:
                status, result = 401, {"error": {"message": "Simulated interruption"}}
            else:
                if grouped:
                    omitted_inputs.extend(
                        row["input"] for row in rows if row["paragraph"] == 1
                    )
                    rows = [row for row in rows if row["paragraph"] != 1]
                elif protected:
                    retried_inputs.extend(row["input"] for row in rows)
                translated = [
                    [
                        row["id"],
                        "用于校验的中文译文。" * max(1, len(row["input"]) // 40),
                    ]
                    for row in reversed(rows)
                ]
                if not grouped:
                    translated = [
                        {"id": key, "output": output} for key, output in translated
                    ]
                status, result = (
                    200,
                    {
                        "choices": [
                            {
                                "finish_reason": "length" if grouped else "stop",
                                "message": {"content": json.dumps(translated)},
                            }
                        ]
                    },
                )
            payload = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass

    async def run(api, output):
        return [
            event
            async for event in desktop.TranslationService(
                fixed_concurrency=1
            ).translate([source], output, api)
        ][-1]

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            api = ApiSettings(
                f"http://127.0.0.1:{server.server_port}/v1", "mock", "mock"
            )
            first = asyncio.run(run(api, tmp_path / "interrupted"))
            assert first["type"] == "error"
            assert request_types == ["batch", "grouped"]
            Handler.interrupt = False
            request_types.clear()
            resumed = asyncio.run(run(api, tmp_path / "resumed"))
        finally:
            server.shutdown()
            thread.join()

    assert resumed["type"] == "finish", resumed
    assert resumed["total"] == 5 and resumed["pending"] == 0
    assert request_types == ["grouped", "protected"]
    assert omitted_inputs and retried_inputs == omitted_inputs
    feedback = resumed["stats"]["passes"][-1]["batch_feedback"]
    assert feedback["resumed_placeholder_repairs"] == 3
    assert feedback["protected_repair_batches"] == 1
    assert feedback["grouped_protected_repairs"] == 3


def _make_document(path, *, replace_last=False):
    with pymupdf.open() as pdf:
        for page in range(12):
            sheet = pdf.new_page()
            sheet.insert_text(
                (66, 70), f"Section {page + 1}. Experimental Results", fontsize=17
            )
            for paragraph in range(3):
                label = (
                    "P11A9"
                    if replace_last and (page, paragraph) == (11, 2)
                    else f"P{page:02d}A{paragraph}"
                )
                text = (
                    f"Study group {label} reports the following observations. "
                    + "The experiment compares the predicted value with measurements "
                    "obtained from the controlled sample under different conditions. "
                    * 8
                )
                y = 115 + paragraph * 200
                assert (
                    sheet.insert_textbox((66, y, 534, y + 185), text, fontsize=11) >= 0
                )
        pdf.save(path)


@pytest.mark.usefixtures("native_pdf_assets")
def test_document_queue_repairs_and_resumes_actual_pdf(tmp_path, monkeypatch):
    source = tmp_path / "scheduler.pdf"
    variant = tmp_path / "scheduler-variant.pdf"
    _make_document(source)
    _make_document(variant, replace_last=True)
    lock = Lock()
    starts = []
    completions = []
    names = Counter()
    output_caps = {}
    removed = []
    cut_inputs = []
    batches_started = 0
    singles_started = 0
    truncated = False
    unchanged_attempts = Counter()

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
                output_caps[request] = body.get("max_completion_tokens")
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
                        with lock:
                            cut_inputs.extend(item["input"] for item in items[-2:])
                        items = items[:-2]
                    text = json.dumps(
                        [
                            {"id": item["id"], "output": translated(item["input"])}
                            for item in items
                        ]
                    )
                elif kind == "single":
                    target = removed[0] if removed else None
                    if target and target in prompt:
                        unchanged_attempts[target] += 1
                        text = (
                            source_text
                            if unchanged_attempts[target] <= 3
                            else translated(source_text)
                        )
                    else:
                        text = translated(source_text)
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

    async def run(api, name, input_file=source):
        events = [
            event
            async for event in desktop.TranslationService().translate(
                [input_file], tmp_path / name, api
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

    monkeypatch.setattr(
        desktop,
        "_checkpoint_and_layout_key",
        lambda file, _settings: (tmp_path / "run.sqlite", file.name),
    )
    glossary = tmp_path / "terms.csv"
    glossary.write_text(
        "source,target\nexperiment,experimental trial\n", encoding="utf-8"
    )
    contexts = {"ignore_cache": True, "glossaries": str(glossary)}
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
    monkeypatch.setenv("ZHIYI_MODEL_MAX_OUTPUT_TOKENS", "1788")
    monkeypatch.setenv("ZHIYI_MODEL_TOKENIZER", "o200k_base")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api = ApiSettings(
            f"http://127.0.0.1:{server.server_port}/v1", "test", "test-model"
        )
        metrics = asyncio.run(run(api, "first"))
        assert metrics["http_429"] == 1
        assert metrics["http_5xx"] == 1
        assert metrics["request_errors"]["rate_limit_unspecified"] == 1
        assert metrics["request_errors"]["server_error"] == 1
        assert metrics["http_error_statuses"] == {429: 1, 503: 1}
        assert metrics["response_errors"]["truncated_response"] >= 1
        assert metrics["retries"] == 5
        assert metrics["peak_in_flight"] >= 4
        assert metrics["limit_changes"][0]["to"] == 3
        assert metrics["http_admission_wait_seconds"] == 0
        assert metrics["truncated_batches"] == 1
        assert metrics["batch_feedback"]["combined_repairs"] == 1
        encoding = tiktoken.get_encoding("o200k_base")
        widened = False
        for request, kind, prompt, _ in starts:
            if kind == "batch":
                cap = output_caps[request]
                items = json.loads(prompt.split(_BATCH_INPUT, 1)[1])
                source_tokens = sum(
                    len(encoding.encode_ordinary(item["input"])) for item in items
                )
                reserve = max(
                    source_tokens + (source_tokens + 1) // 2 + 24 * len(items) + 64, 256
                )
                ceiling = min(1788, 2300 - len(encoding.encode_ordinary(prompt)) - 64)
                initial = min(ceiling, reserve + reserve // 2)
                assert initial <= cap <= ceiling
                widened |= cap > initial
        assert widened, "the native request path should widen output after truncation"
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
        assert len(removed) == 1 and len(repaired) == 4
        assert unchanged_attempts[removed[0]] == 4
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

        def batch_inputs(prompt):
            return {
                row["input"] for row in json.loads(prompt.split(_BATCH_INPUT, 1)[1])
            }

        assert len(cut_inputs) == 2
        assert any(
            batch_inputs(prompt) == set(cut_inputs)
            for _, kind, prompt, _ in starts
            if kind == "batch"
        )
        limited_inputs = batch_inputs(indexed[limited[0]][1])
        retries = [
            at
            for _, kind, prompt, at in starts
            if kind == "batch"
            and at > limited[1]
            and limited_inputs & batch_inputs(prompt)
        ]
        assert retries and min(retries) - limited[1] >= 0.58
        assert any(
            at > unavailable[1] and prompt != indexed[unavailable[0]][1]
            for _, kind, prompt, at in starts
            if kind == "batch"
        )
        original_count = len(starts)
        resumed = asyncio.run(run(api, "resumed"))
        assert resumed["dispatch_admissions"] == 0
        assert len(starts) == original_count

        regrouped = asyncio.run(run(api, "regrouped", variant))
        assert regrouped["dispatch_admissions"] == 1
        [(_, _, new_prompt, _)] = starts[original_count:]
        [new_item] = json.loads(new_prompt.split(_BATCH_INPUT, 1)[1])
        assert "P11A9" in new_item["input"]

        glossary.write_text(
            "source,target\nexperiment,controlled trial\n", encoding="utf-8"
        )
        previous = len(starts)
        changed_terms = asyncio.run(run(api, "changed-glossary"))
        assert changed_terms["dispatch_admissions"] > 0
        assert any(
            "controlled trial" in prompt for _, _, prompt, _ in starts[previous:]
        )

        contexts["custom_system_prompt"] = (
            "Translate the paper using a different editorial style."
        )
        previous = len(starts)
        changed = asyncio.run(run(api, "changed-context"))
        assert changed["dispatch_admissions"] > 0
        assert any(
            contexts["custom_system_prompt"] in prompt
            for _, _, prompt, _ in starts[previous:]
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
