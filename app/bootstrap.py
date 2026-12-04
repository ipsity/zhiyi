import sys
from pathlib import Path
from zipfile import BadZipFile

from babeldoc.assets.assets import async_warmup
from pdf2zh_next.desktop_assets import ZH_ASSETS_FILENAME
from pdf2zh_next.desktop_assets import restore_zh_assets

_assets_ready = False


async def prepare_assets() -> None:
    global _assets_ready
    if _assets_ready:
        return

    try:
        if getattr(sys, "frozen", False):
            assets = Path(sys.executable).with_name("assets")
            restore_zh_assets(assets / ZH_ASSETS_FILENAME)
        else:
            await async_warmup()
    except (OSError, ValueError, BadZipFile, SystemExit) as error:
        raise RuntimeError(
            "无法准备 PDF 引擎资源，请检查网络或重新解压程序。"
        ) from error
    _assets_ready = True
