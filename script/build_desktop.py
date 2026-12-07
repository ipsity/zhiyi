import argparse
import shutil
import struct
import subprocess
import sys
from hashlib import sha3_256
from importlib.metadata import distributions
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED
from zipfile import ZipFile

from babeldoc import _rust_il
from babeldoc.assets.assets import generate_offline_assets_package
from babeldoc.assets.assets import get_offline_assets_tag
from pdf2zh_next.const import BABELDOC_SCHEDULER_ABI
from pdf2zh_next.desktop_assets import ZH_ASSETS_FILENAME
from pdf2zh_next.desktop_assets import zh_asset_checksums

ROOT = Path(__file__).resolve().parent.parent
BABELDOC_COMMIT = "082cfd5b71eb6372a303dc692102314b7d9f5d43"


def build_zh_assets(assets: Path) -> Path:
    full_bundle = assets / f"offline_assets_{get_offline_assets_tag()}.zip"
    if not full_bundle.is_file():
        generate_offline_assets_package(assets)

    destination = assets / ZH_ASSETS_FILENAME
    with NamedTemporaryFile(dir=assets, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with (
            ZipFile(full_bundle) as source,
            ZipFile(
                temporary, "w", compression=ZIP_DEFLATED, compresslevel=9
            ) as target,
        ):
            for member, checksum in zh_asset_checksums().items():
                data = source.read(member)
                if sha3_256(data).hexdigest() != checksum:
                    raise ValueError(f"Invalid BabelDOC resource: {member}")
                target.writestr(member, data)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def write_licenses(destination: Path) -> None:
    destination.mkdir(exist_ok=True)
    entries = []
    for distribution in distributions():
        name = distribution.metadata["Name"]
        license_text = distribution.metadata.get(
            "License-Expression"
        ) or distribution.metadata.get("License")
        entries.append(
            f"{name} {distribution.version}\t{(license_text or '').splitlines()[0] if license_text else ''}"
        )
        for file in distribution.files or ():
            filename = file.name.lower()
            if not (
                filename.startswith(("license", "copying", "notice"))
                or "licenses" in file.parts
            ):
                continue
            source = distribution.locate_file(file)
            relative_path = Path(file.name) if ".." in file.parts else Path(*file.parts)
            target = destination / name / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    (destination / "packages.tsv").write_text(
        "\n".join(sorted(entries)) + "\n", encoding="utf-8"
    )
    (destination / "BabelDOC-assets.txt").write_text(
        "BabelDOC 0.8.1 offline resources (Simplified Chinese font subset)\n"
        "Fonts and CMaps: https://github.com/funstory-ai/BabelDOC-Assets#fonts-and-licenses\n"
        "Model and tokenizer files: see the upstream URLs and checksums in "
        "source/BabelDOC-v0.8.1.zip, babeldoc/assets/embedding_assets_metadata.py\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a Windows x64 Zhiyi release folder."
    )
    parser.add_argument(
        "--babeldoc-source", type=Path, default=ROOT.parent / "babeldoc"
    )
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    if (
        sys.platform != "win32"
        or struct.calcsize("P") != 8
        or sys.version_info[:3] != (3, 12, 16)
    ):
        parser.error("Use Windows x64 and CPython 3.12.16.")
    if getattr(_rust_il, "ZHIYI_PAGE_BATCHING", 0) != BABELDOC_SCHEDULER_ABI:
        parser.error(
            "Install the patched wheel built by script/build_babeldoc_wheel.py before packaging."
        )

    babeldoc_source = args.babeldoc_source.resolve()
    git = shutil.which("git")
    if babeldoc_source.is_file():
        with ZipFile(babeldoc_source) as source_archive:
            if source_archive.comment.decode("ascii").strip() != BABELDOC_COMMIT:
                parser.error(
                    "The BabelDOC source archive must match the v0.8.1 commit."
                )
    elif git:
        subprocess.run(
            [git, "-C", str(babeldoc_source), "cat-file", "-e", BABELDOC_COMMIT],
            check=True,
        )
    else:
        parser.error(
            "Provide the BabelDOC source archive or a Git checkout with Git on PATH."
        )
    scratch = ROOT / "build"
    assets_zip = build_zh_assets(scratch / "assets")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--windowed",
            "--name",
            "知译",
            "--contents-directory",
            "runtime",
            "--paths",
            str(ROOT),
            "--additional-hooks-dir",
            str(ROOT / "script" / "pyinstaller-hooks"),
            "--collect-data",
            "babeldoc",
            "--collect-submodules",
            "babeldoc",
            "--copy-metadata",
            "babeldoc",
            "--collect-submodules",
            "tiktoken_ext",
            "--hidden-import",
            "pdf2zh_next.translator.translator_impl.openai",
            "--hidden-import",
            "winrt.windows.foundation",
            "--hidden-import",
            "winrt.windows.foundation.collections",
            "--specpath",
            str(scratch),
            "--workpath",
            str(scratch / "pyinstaller"),
            "--distpath",
            str(args.dist_dir.resolve()),
            str(ROOT / "app" / "main.py"),
        ],
        cwd=ROOT,
        check=True,
    )
    release = args.dist_dir.resolve() / "知译"
    (release / "assets").mkdir()
    shutil.copyfile(assets_zip, release / "assets" / assets_zip.name)
    shutil.copyfile(ROOT / "README-知译.md", release / "README.md")
    shutil.copyfile(ROOT / "LICENSE", release / "LICENSE")
    write_licenses(release / "THIRD_PARTY_LICENSES")

    release_src = release / "source" / "Zhiyi"
    release_src.mkdir(parents=True)
    for directory in ("app", "pdf2zh_next", "test", "tests"):
        shutil.copytree(
            ROOT / directory,
            release_src / directory,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    (release_src / "script").mkdir()
    for filename in (
        Path(__file__).name,
        "build_babeldoc_wheel.py",
        "babeldoc-batching.patch",
    ):
        shutil.copyfile(ROOT / "script" / filename, release_src / "script" / filename)
    shutil.copytree(
        ROOT / "script" / "pyinstaller-hooks",
        release_src / "script" / "pyinstaller-hooks",
    )
    for filename in (
        "LICENSE",
        "README.md",
        "README-知译.md",
        "PHASE1-REPORT.md",
        "pyproject.toml",
        "uv.lock",
        "setup.cfg",
    ):
        shutil.copyfile(ROOT / filename, release_src / filename)
    source_zip = release_src.parent / "BabelDOC-v0.8.1.zip"
    if babeldoc_source.is_file():
        shutil.copyfile(babeldoc_source, source_zip)
    else:
        subprocess.run(
            [
                git,
                "-C",
                str(babeldoc_source),
                "archive",
                "--format=zip",
                "--prefix=BabelDOC/",
                f"--output={source_zip}",
                BABELDOC_COMMIT,
            ],
            check=True,
        )
    print(release / "知译.exe")


if __name__ == "__main__":
    main()
