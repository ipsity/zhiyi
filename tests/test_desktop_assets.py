from hashlib import sha3_256
from zipfile import ZipFile

import pytest
from pdf2zh_next import desktop_assets


def test_zh_family_matches_offline_bundle(monkeypatch):
    metadata = desktop_assets.embedding_assets_metadata
    upstream = metadata.get_font_family
    monkeypatch.setattr(metadata, "get_font_family", upstream)

    desktop_assets.use_zh_font_family()

    family = metadata.get_font_family("zh")
    font_files = {f"fonts/{name}" for names in family.values() for name in names}
    manifest = desktop_assets.zh_asset_checksums()
    assert len(font_files) == 7
    assert font_files == {name for name in manifest if name.startswith("fonts/")}
    assert {name.split("/")[0] for name in manifest} == {
        "fonts",
        "models",
        "cmap",
        "tiktoken",
    }
    assert metadata.get_font_family("en") is upstream("en")


def test_restore_rejects_bad_digest_without_replacing_cache(monkeypatch, tmp_path):
    target = tmp_path / "font.ttf"
    target.write_bytes(b"old cache")
    archive = tmp_path / "assets.zip"
    member = "fonts/font.ttf"
    expected = b"verified font"
    monkeypatch.setattr(desktop_assets, "get_cache_file_path", lambda *_: target)
    monkeypatch.setattr(
        desktop_assets,
        "zh_asset_checksums",
        lambda: {member: sha3_256(expected).hexdigest()},
    )

    with ZipFile(archive, "w") as bundle:
        bundle.writestr(member, b"invalid content")
    with pytest.raises(ValueError, match="资源文件校验失败"):
        desktop_assets.restore_zh_assets(archive)
    assert target.read_bytes() == b"old cache"
    assert set(tmp_path.iterdir()) == {target, archive}

    with ZipFile(archive, "w") as bundle:
        bundle.writestr(member, expected)
    desktop_assets.restore_zh_assets(archive)
    assert target.read_bytes() == expected
