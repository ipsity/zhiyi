import os

import pytest
from babeldoc import _rust_il
from babeldoc.const import CACHE_FOLDER


@pytest.fixture
def native_pdf_assets():
    missing = []
    if getattr(_rust_il, "ZHIYI_PAGE_BATCHING", 0) < 11:
        missing.append("the patched BabelDOC scheduler wheel (marker 11)")
    if not (
        CACHE_FOLDER / "models/doclayout_yolo_docstructbench_imgsz1024.onnx"
    ).is_file():
        missing.append("the cached BabelDOC layout model")
    if missing:
        message = "Requires " + " and ".join(missing)
        if os.environ.get("ZHIYI_REQUIRE_PDF_TESTS") == "1":
            pytest.fail(message)
        pytest.skip(message)
