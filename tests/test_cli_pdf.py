import json
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pymupdf
import pytest
from pdf2zh_next.translator.model_budget import SINGLE_INPUT

_FILES = Path(__file__).resolve().parents[1] / "test" / "file"
_BATCH_INPUT = "## Here is the input:\n\n"


def _translated(source):
    placeholders = re.findall(r"\{v\d+\}|<style[^>]*>|</style>", source)
    return "译文内容。" * max(1, len(source) // 30) + " ".join(placeholders)


@pytest.mark.parametrize(
    "filename", ["translate.cli.plain.text.pdf", "translate.cli.text.with.figure.pdf"]
)
@pytest.mark.usefixtures("native_pdf_assets")
def test_cli_translates_pdf_with_local_api(tmp_path, filename):
    called = []

    class MockOpenAI(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            assert self.headers["Authorization"] == "Bearer ci-local-key"
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = data["messages"][-1]["content"]
            if _BATCH_INPUT in prompt:
                items = json.loads(prompt.split(_BATCH_INPUT, 1)[1])
                content = json.dumps(
                    [
                        {"id": item["id"], "output": _translated(item["input"])}
                        for item in items
                    ]
                )
                called.append("translation")
            elif SINGLE_INPUT in prompt:
                content = _translated(prompt.split(SINGLE_INPUT, 1)[1])
                called.append("translation")
            else:
                content = "译文"
            reply = json.dumps(
                {
                    "choices": [
                        {"message": {"content": content}, "finish_reason": "stop"}
                    ]
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, _format, *_args):
            pass

    source = _FILES / filename
    output = tmp_path / "output"
    output.mkdir()
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAI)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pdf2zh_next.main",
                str(source),
                "--output",
                str(output),
                "--openaicompatible",
                "--openai-compatible-base-url",
                f"http://127.0.0.1:{server.server_port}/v1",
                "--openai-compatible-model",
                "ci-mock",
                "--openai-compatible-api-key",
                "ci-local-key",
                "--no-auto-extract-glossary",
                "--ignore-cache",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert result.returncode == 0, result.stdout + result.stderr
    assert called, result.stdout + result.stderr
    mono = next(iter(output.glob("*.mono.pdf")), None)
    assert mono is not None, result.stdout + result.stderr
    with pymupdf.open(source) as original, pymupdf.open(mono) as translated:
        assert len(translated) == len(original)
        assert any("译文" in page.get_text() for page in translated)
