"""Build the pinned BabelDOC wheel with Zhiyi's document scheduler patch."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

BABELDOC_COMMIT = "082cfd5b71eb6372a303dc692102314b7d9f5d43"
ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--babeldoc-source", type=Path, default=ROOT.parent / "babeldoc"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "babeldoc-wheels")
    args = parser.parse_args()
    source = args.babeldoc_source.resolve()
    out = args.out.resolve()
    patch = Path(__file__).with_name("babeldoc-batching.patch")
    git, cargo, uv = (shutil.which(executable) for executable in ("git", "cargo", "uv"))
    if not (git and cargo and uv):
        parser.error("Git, Cargo and uv must be on PATH.")
    with TemporaryDirectory(prefix="zhiyi-babeldoc-") as folder:
        tmp = Path(folder)
        archive_path = source
        if source.is_dir():
            archive_path = tmp / "upstream.zip"
            subprocess.run(
                [
                    git,
                    "-C",
                    str(source),
                    "archive",
                    "--format=zip",
                    "--prefix=BabelDOC/",
                    f"--output={archive_path}",
                    BABELDOC_COMMIT,
                ],
                check=True,
            )
        with ZipFile(archive_path) as archive:
            if archive.comment.decode("ascii").strip() != BABELDOC_COMMIT:
                parser.error("BabelDOC source must match the pinned v0.8.1 commit.")
            archive.extractall(tmp)
        checkout = tmp / "BabelDOC"
        env = os.environ.copy()
        env["GIT_CEILING_DIRECTORIES"] = str(tmp)
        subprocess.run([git, "apply", str(patch)], cwd=checkout, env=env, check=True)
        bridge = checkout / "rust" / "py_bridge" / "src" / "lib.rs"
        if '"ZHIYI_PAGE_BATCHING", 11' not in bridge.read_text(encoding="utf-8"):
            raise RuntimeError("The document scheduler patch was not applied.")
        env.setdefault("CARGO_TARGET_DIR", str(ROOT / "build" / "babeldoc-native"))
        if sys.platform == "win32" and not env.get("CFLAGS_x86_64_pc_windows_msvc"):
            # Match BabelDOC's Windows build, which supplies zlib headers for FreeType.
            subprocess.run(
                [
                    cargo,
                    "fetch",
                    "--locked",
                    "--manifest-path",
                    "rust/py_bridge/Cargo.toml",
                ],
                cwd=checkout,
                env=env,
                check=True,
            )
            cargo_home = Path(env.get("CARGO_HOME", Path.home() / ".cargo"))
            zlib = next(cargo_home.glob("registry/src/*/libz-sys-*/src/zlib/zlib.h"))
            env["INCLUDE"] = f"{zlib.parent};{env.get('INCLUDE', '')}"
        test_env = {**env, "PYO3_PYTHON": sys.executable}
        test_env.pop("PYO3_BUILD_EXTENSION_MODULE", None)
        subprocess.run(
            [
                cargo,
                "test",
                "--locked",
                "--profile",
                "fastopt",
                "--lib",
                "-p",
                "babeldoc-pipeline-stages",
                "-p",
                "babeldoc-py-bridge",
                "--manifest-path",
                "rust/Cargo.toml",
            ],
            cwd=checkout,
            env=test_env,
            check=True,
        )
        subprocess.run(
            [
                uv,
                "run",
                "--no-project",
                "--with",
                "maturin==1.15.0",
                "maturin",
                "build",
                "--profile",
                "fastopt",
                "--locked",
                "--features",
                "pyo3/extension-module",
                "--out",
                str(out),
                "-i",
                sys.executable,
            ],
            cwd=checkout,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
