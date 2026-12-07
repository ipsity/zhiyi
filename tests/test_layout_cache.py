import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from babeldoc.docvision.base_doclayout import DocLayoutModel
from babeldoc.docvision.base_doclayout import YoloBox
from babeldoc.docvision.base_doclayout import YoloResult
from pdf2zh_next.layout_cache import CachedLayoutModel
from pdf2zh_next.layout_cache import capture_layouts
from pdf2zh_next.layout_gpu import _LayoutSession


@pytest.mark.parametrize("cancelled", [False, True])
def test_layout_replay_is_retained_only_while_document_is_incomplete(
    monkeypatch, tmp_path, cancelled
):
    cache = tmp_path / "saved"
    staging = tmp_path / "cold"
    pages = [SimpleNamespace(page_number=index) for index in range(2)]
    box = YoloBox(
        xyxy=np.array([1, 2, 3, 4], dtype=np.float32), conf=np.float32(0.9), cls=0
    )
    detections = [YoloResult(["text"], boxes=[box]), YoloResult([], boxes=[])]
    underlying = Mock()
    underlying.handle_document.side_effect = lambda *_: zip(
        pages, detections, strict=True
    )
    load = Mock(return_value=underlying)
    monkeypatch.setattr(DocLayoutModel, "load_available", load)
    config = SimpleNamespace(raise_if_cancelled=lambda: None)

    def cold_run():
        with capture_layouts(cache, staging):
            cold = CachedLayoutModel(cache, staging, "same-pdf", None)
            assert [
                item[1] for item in cold.handle_document(pages, None, config, None)
            ] == detections
            assert cold.misses == 2
            assert not cache.exists()
            if cancelled:
                raise asyncio.CancelledError

    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            cold_run()
    else:
        cold_run()
    assert len(list(cache.glob("*.json"))) == 1

    staging = tmp_path / "warm"
    with capture_layouts(cache, staging) as complete:
        warm = CachedLayoutModel(cache, staging, "same-pdf", None)
        first, second = list(warm.handle_document(pages, None, config, None))
        assert first[0] is pages[0]
        assert second[0] is pages[1]
        [restored] = first[1].boxes
        assert restored.xyxy.dtype == box.xyxy.dtype
        np.testing.assert_array_equal(restored.xyxy, box.xyxy)
        assert restored.conf == box.conf
        assert first[1].names[restored.cls] == "text"
        assert not second[1].boxes
        assert warm.hits == 2
        load.assert_called_once_with()
        complete()
    assert not list(cache.glob("*.json"))


def test_layout_gpu_failure_replays_current_page_then_stays_on_cpu():
    cpu = Mock()
    cpu.get_outputs.return_value = [SimpleNamespace(name="output")]
    winml = Mock()
    winml.LearningModelBinding.side_effect = OSError("GPU device lost")
    session = _LayoutSession(cpu, Mock(), winml)
    first = {"images": object()}
    second = {"images": object()}

    assert session.run(None, first) is cpu.run.return_value
    assert session.run(None, second) is cpu.run.return_value
    assert session.pages == 0
    assert [call.args for call in cpu.run.call_args_list] == [
        (None, first),
        (None, second),
    ]
    winml.LearningModelBinding.assert_called_once()
