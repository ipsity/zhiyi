"""Reuse completed BabelDOC layout detections when resuming an incomplete PDF."""

import json
import logging
from contextlib import contextmanager
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pymupdf
from babeldoc.assets.embedding_assets_metadata import (
    DOCLAYOUT_YOLO_DOCSTRUCTBENCH_IMGSZ1024ONNX_SHA3_256,
)
from babeldoc.docvision.base_doclayout import DocLayoutModel
from babeldoc.docvision.base_doclayout import YoloBox
from babeldoc.docvision.base_doclayout import YoloResult

from pdf2zh_next.layout_gpu import accelerate_layout

logger = logging.getLogger(__name__)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            tmp = Path(stream.name)
            stream.write(content)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


@contextmanager
def capture_layouts(cache: Path, staging: Path):
    """Promote finished layouts on failure, partial output, or cancellation."""
    complete = False

    def mark_complete():
        nonlocal complete
        complete = True

    try:
        yield mark_complete
    finally:
        try:
            if complete:
                for entry in cache.glob("*.json"):
                    entry.unlink(missing_ok=True)
            else:
                for entry in staging.glob("*.json"):
                    _write(cache / entry.name, entry.read_text(encoding="utf-8"))
        except OSError:
            logger.warning("Could not update document layout cache", exc_info=True)


def _encode(result: YoloResult) -> list:
    return [
        [
            32 if isinstance(box.xyxy[0], np.float32) else 64,
            [float(coord) for coord in box.xyxy],
            float(box.conf),
            result.names[box.cls],
        ]
        for box in result.boxes
    ]


def _decode(rows: list) -> YoloResult:
    labels, boxes = [], []
    for bits, coords, confidence, label in rows:
        if (
            bits not in (32, 64)
            or len(coords) != 4
            or not all(isfinite(value) for value in coords)
            or not isfinite(confidence)
            or not isinstance(label, str)
        ):
            raise ValueError("Invalid cached layout box")
        boxes.append(
            YoloBox(
                xyxy=np.asarray(coords, dtype=np.float32 if bits == 32 else np.float64),
                conf=np.float64(confidence),
                cls=len(labels),
            )
        )
        labels.append(label)
    return YoloResult(labels, boxes=boxes)


class CachedLayoutModel(DocLayoutModel):
    """Wrap the default layout model and replay its per-page detections."""

    def __init__(self, cache, staging, fingerprint, split_size):
        self._cache = cache
        self._staging = staging
        self._fingerprint = fingerprint
        self._split_size = split_size
        self._model = None
        self.hits = 0
        self.misses = 0
        self.gpu_pages = 0

    def _layout_model(self):
        if self._model is None:
            self._model = DocLayoutModel.load_available()
        return self._model

    @property
    def stride(self):
        return self._layout_model().stride

    def handle_document(self, pages, mupdf_doc, translate_config, save_debug_image):
        pages_by_number = {page.page_number: page for page in pages}
        part = (
            translate_config.get_working_file_path("input.pdf").parent.name
            if self._split_size
            else None
        )
        identity = (
            1,
            DOCLAYOUT_YOLO_DOCSTRUCTBENCH_IMGSZ1024ONNX_SHA3_256,
            pymupdf.VersionBind,
            self._fingerprint,
            self._split_size,
            part,
            list(pages_by_number),
        )
        name = sha256(json.dumps(identity).encode()).hexdigest() + ".json"
        translate_config.raise_if_cancelled()
        try:
            content = (self._cache / name).read_text(encoding="utf-8")
            cached = [(number, _decode(rows)) for number, rows in json.loads(content)]
            if [number for number, _ in cached] != list(pages_by_number):
                raise ValueError("Cached page sequence differs")
        except (OSError, TypeError, ValueError, OverflowError):
            cached = None

        if cached is not None:
            self.hits += len(cached)
            self._stage(name, content)
            for number, result in cached:
                translate_config.raise_if_cancelled()
                yield pages_by_number[number], result
            return

        self.misses += len(pages)
        recorded = []
        model = self._layout_model()
        with accelerate_layout(model, len(pages)) as gpu:
            try:
                for page, result in model.handle_document(
                    pages, mupdf_doc, translate_config, save_debug_image
                ):
                    recorded.append((page.page_number, _encode(result)))
                    yield page, result
            finally:
                if gpu is not None:
                    self.gpu_pages += gpu.pages
        if [number for number, _ in recorded] == list(pages_by_number):
            self._stage(name, json.dumps(recorded, separators=(",", ":")))

    def _stage(self, name, content):
        try:
            _write(self._staging / name, content)
        except OSError:
            logger.warning("Could not stage document layouts", exc_info=True)
