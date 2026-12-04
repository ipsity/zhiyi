import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from babeldoc.assets import embedding_assets_metadata
from babeldoc.assets.assets import generate_all_assets_file_list
from babeldoc.assets.assets import verify_file
from babeldoc.const import get_cache_file_path

ZH_ASSETS_FILENAME = "offline_assets_zh.zip"
ZH_FONT_FAMILY = {
    "normal": [
        "SourceHanSerifCN-Bold.ttf",
        "SourceHanSerifCN-Regular.ttf",
        "SourceHanSansCN-Bold.ttf",
        "SourceHanSansCN-Regular.ttf",
    ],
    "script": ["LXGWWenKaiGB-Regular.1.520.ttf"],
    "fallback": ["GoNotoKurrent-Regular.ttf", "GoNotoKurrent-Bold.ttf"],
    "base": ["SourceHanSansCN-Regular.ttf"],
}


def zh_asset_checksums() -> dict[str, str]:
    embedding_assets_metadata.verify_font_family(ZH_FONT_FAMILY)
    fonts = {name for group in ZH_FONT_FAMILY.values() for name in group}
    return {
        f"{folder}/{item['name']}": item["sha3_256"]
        for folder, items in generate_all_assets_file_list().items()
        for item in items
        if folder != "fonts" or item["name"] in fonts
    }


def use_zh_font_family() -> None:
    upstream_get_font_family = embedding_assets_metadata.get_font_family

    def get_font_family(language: str) -> dict:
        # BabelDOC expands the upstream groups with fonts from other languages.
        if language.lower() == "zh":
            return ZH_FONT_FAMILY
        return upstream_get_font_family(language)

    embedding_assets_metadata.get_font_family = get_font_family


def restore_zh_assets(archive: Path) -> None:
    checksums = zh_asset_checksums()
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(checksums) or set(names) != checksums.keys():
            raise ValueError("简体中文资源包的文件清单不匹配。")

        for member, checksum in checksums.items():
            folder, filename = member.split("/", 1)
            target = get_cache_file_path(filename, folder)
            if verify_file(target, checksum):
                continue

            tmp = NamedTemporaryFile(dir=target.parent, delete=False)
            temporary_path = Path(tmp.name)
            try:
                with tmp, bundle.open(member) as stream:
                    shutil.copyfileobj(stream, tmp)
                if not verify_file(temporary_path, checksum):
                    raise ValueError(f"资源文件校验失败：{member}")
                temporary_path.replace(target)
            finally:
                temporary_path.unlink(missing_ok=True)
