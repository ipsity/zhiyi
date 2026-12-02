import sys
from pathlib import Path

from babeldoc.assets.assets import async_warmup
from babeldoc.assets.assets import restore_offline_assets_package_async

_assets_ready = False


async def prepare_assets() -> None:
    global _assets_ready
    if _assets_ready:
        return

    try:
        if getattr(sys, "frozen", False):
            assets = Path(sys.executable).with_name("assets")
            await restore_offline_assets_package_async(assets)
        await async_warmup()
    except SystemExit as error:
        raise RuntimeError(
            "无法准备 PDF 引擎资源，请检查网络或重新解压程序。"
        ) from error
    _assets_ready = True
