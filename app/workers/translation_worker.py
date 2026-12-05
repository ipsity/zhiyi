from __future__ import annotations

import asyncio
from contextlib import aclosing
from pathlib import Path
from threading import Lock

from app.bootstrap import prepare_assets
from app.services.settings_service import ApiSettings
from app.services.translation_service import TranslationService
from PySide6.QtCore import QThread
from PySide6.QtCore import Signal


class ConnectionTestWorker(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(
        self, service: TranslationService, api: ApiSettings, *, reuse=False
    ) -> None:
        super().__init__()
        self._service = service
        self._api = api
        self._reuse = reuse

    def run(self) -> None:
        try:
            model = asyncio.run(
                self._service.test_connection(self._api, reuse=self._reuse)
            )
        except Exception as error:
            self.failed.emit(str(error))
        else:
            self.succeeded.emit(model)


class TranslationWorker(QThread):
    event_received = Signal(dict)
    failed = Signal(str)
    completed = Signal()
    cancelled = Signal()

    def __init__(
        self,
        service: TranslationService,
        files: list[Path],
        output_directory: Path,
        api: ApiSettings,
    ) -> None:
        super().__init__()
        self._service = service
        self._files = files
        self._output_directory = output_directory
        self._api = api
        self._lock = Lock()
        self._cancel_requested = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None

    def cancel(self) -> None:
        with self._lock:
            if self._cancel_requested:
                return
            self._cancel_requested = True
            if self._loop is not None and self._task is not None:
                self._loop.call_soon_threadsafe(self._task.cancel)

    def run(self) -> None:
        try:
            asyncio.run(self._run_translation())
        except asyncio.CancelledError:
            self.cancelled.emit()
        except Exception as error:
            message = str(error)
            if self._api.api_key:
                message = message.replace(self._api.api_key, "••••••")
            self.failed.emit(message)
        else:
            self.completed.emit()

    async def _run_translation(self) -> None:
        with self._lock:
            if self._cancel_requested:
                raise asyncio.CancelledError
            self._loop = asyncio.get_running_loop()
            self._task = asyncio.create_task(self._consume())
        try:
            await self._task
        finally:
            with self._lock:
                self._task = None
                self._loop = None

    async def _consume(self) -> None:
        self.event_received.emit({"type": "preparing"})
        await prepare_assets()
        async with aclosing(
            self._service.translate(self._files, self._output_directory, self._api)
        ) as stream:
            async for event in stream:
                if event.get("type") == "error":
                    message = str(event.get("error", "翻译失败。"))
                    if "scan" in message.lower():
                        message = (
                            "这份 PDF 缺少可翻译的文本。请使用带可复制文本的 PDF。"
                        )
                    raise RuntimeError(message)
                self.event_received.emit(event)
