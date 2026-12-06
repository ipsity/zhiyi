import os

import pytest
from babeldoc import _rust_il
from babeldoc.const import CACHE_FOLDER
from pdf2zh_next.const import BABELDOC_SCHEDULER_ABI


@pytest.fixture
def native_pdf_assets():
    missing = []
    if getattr(_rust_il, "ZHIYI_PAGE_BATCHING", 0) != BABELDOC_SCHEDULER_ABI:
        missing.append(
            f"the patched BabelDOC scheduler wheel (marker {BABELDOC_SCHEDULER_ABI})"
        )
    if not (
        CACHE_FOLDER / "models/doclayout_yolo_docstructbench_imgsz1024.onnx"
    ).is_file():
        missing.append("the cached BabelDOC layout model")
    if missing:
        message = "Requires " + " and ".join(missing)
        if os.environ.get("ZHIYI_REQUIRE_PDF_TESTS") == "1":
            pytest.fail(message)
        pytest.skip(message)
