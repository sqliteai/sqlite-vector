"""
Builds the Orbit SQLite extension from this repository's C sources and ships it inside the
wheel (`orbit/lib/`). No prebuilt binaries are downloaded: what you install is what is in `src/`.

Set ORBIT_EXTENSION=/path/to/vector.so to package an already built extension instead of
running `make` (useful when the C toolchain lives in another build stage).
"""
import os
import shutil
import subprocess
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("vector.so", "vector.dylib", "vector.dll")


def _extension() -> Path:
    prebuilt = os.environ.get("ORBIT_EXTENSION")
    if prebuilt:
        return Path(prebuilt)
    subprocess.run(["make", "-C", str(ROOT), "extension"], check=True)
    for name in NAMES:
        built = ROOT / "dist" / name
        if built.exists():
            return built
    raise RuntimeError(f"make extension did not produce any of {NAMES} in {ROOT / 'dist'}")


class BuildWithExtension(build_py):
    def run(self):
        super().run()
        built = _extension()
        target = Path(self.build_lib) / "orbit" / "lib"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, target / built.name)


class PlatformWheel(bdist_wheel):
    """The wheel carries a native library: tag it for this platform, any Python 3."""

    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        _python, _abi, platform = super().get_tag()
        return "py3", "none", platform


setup(cmdclass={"build_py": BuildWithExtension, "bdist_wheel": PlatformWheel})
