"""Run the existing layout network on the Windows GPU when available."""

import logging
import sys
from contextlib import contextmanager

import numpy as np

logger = logging.getLogger(__name__)


class _LayoutSession:
    def __init__(self, cpu, gpu, winml):
        self.cpu = cpu
        self.gpu = gpu
        self.winml = winml
        self.output_name = cpu.get_outputs()[0].name
        self.pages = 0

    def run(self, outputs, inputs):
        if self.gpu is not None:
            try:
                image = inputs["images"]
                binding = self.winml.LearningModelBinding(self.gpu)
                with self.winml.TensorFloat.create_from_array(
                    image.shape, np.ascontiguousarray(image).ravel()
                ) as source:
                    binding.bind("images", source)
                    result = self.gpu.evaluate(binding, "")
                    with (
                        result.outputs[self.output_name].as_(
                            self.winml.TensorFloat
                        ) as tensor,
                        tensor.create_reference() as buffer,
                    ):
                        prediction = (
                            np.frombuffer(buffer, dtype=np.float32)
                            .reshape(tuple(tensor.shape))
                            .copy()
                        )
                self.pages += 1
                return [prediction]
            except (OSError, RuntimeError, ValueError):
                logger.info(
                    "Windows GPU layout failed; continuing on CPU", exc_info=True
                )
                self.gpu = None
        return self.cpu.run(outputs, inputs)


@contextmanager
def accelerate_layout(model, page_count):
    """Use one GPU session per layout pass, with per-page CPU fallback."""
    if sys.platform != "win32" or page_count < 8:
        yield None
        return

    from babeldoc.docvision.doclayout import OnnxModel

    if not isinstance(model, OnnxModel):
        yield None
        return

    cpu = model.model
    gpu = None
    session = None
    uninitialize = None
    try:
        try:
            from winrt import runtime
            from winrt.windows.ai import machinelearning as winml

            runtime.init_apartment(runtime.ApartmentType.MULTI_THREADED)
            uninitialize = runtime.uninit_apartment
            options = winml.LearningModelSessionOptions()
            size = model._FIXED_IMGSZ
            for dim, value in zip(
                cpu.get_inputs()[0].shape, (1, 3, size, size), strict=True
            ):
                if isinstance(dim, str):
                    options.override_named_dimension(dim, value)
            with winml.LearningModel.load_from_file_path(str(model.model_path)) as raw:
                device = winml.LearningModelDevice(
                    winml.LearningModelDeviceKind.DIRECTX_HIGH_PERFORMANCE
                )
                gpu = winml.LearningModelSession(raw, device, options)
            session = _LayoutSession(cpu, gpu, winml)
        except (ImportError, OSError, RuntimeError):
            logger.info("Windows GPU layout unavailable; using CPU", exc_info=True)

        if session is not None:
            model.model = session
        yield session
    finally:
        model.model = cpu
        try:
            if gpu is not None:
                gpu.close()
        except OSError:
            logger.info("Could not close Windows GPU layout session", exc_info=True)
        finally:
            if uninitialize is not None:
                uninitialize()
