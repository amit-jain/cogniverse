"""The runtime image must install every media binary the ingestion processors
shell out to, directly or through a Python wrapper; the ingestor runs this
image, and a missing binary surfaced in a cluster as an empty video, and as
every PDF ingest failing with PDFInfoNotInstalledError, instead of an install
error."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DOCKERFILE = REPO / "libs" / "runtime" / "Dockerfile"
PROCESSORS = REPO / "libs" / "runtime" / "cogniverse_runtime" / "ingestion"


# Python packages that shell out to a system binary, and the apt package
# that provides it.
WRAPPED_BINARIES = {"pdf2image": "poppler-utils"}


def _binaries_invoked_by_processors() -> set[str]:
    found: set[str] = set()
    for path in PROCESSORS.rglob("*.py"):
        text = path.read_text()
        for name in ("ffprobe", "ffmpeg"):
            if re.search(rf'"{name}"\s*,', text):
                found.add(name)
    return found


def _packages_wrapped_by_processors(root: Path = PROCESSORS) -> set[str]:
    found: set[str] = set()
    for path in root.rglob("*.py"):
        text = path.read_text()
        for module, package in WRAPPED_BINARIES.items():
            if re.search(rf"^\s*(from|import) {module}\b", text, re.MULTILINE):
                found.add(package)
    return found


def _apt_packages_in_final_stage() -> set[str]:
    text = DOCKERFILE.read_text()
    final = text[text.rindex("\nFROM ") :]
    packages: set[str] = set()
    for block in re.findall(
        r"apt-get install -y\s*\\\n((?:[ \t]+\S+[ \t]*\\?\n)+)", final
    ):
        for line in block.splitlines():
            token = line.strip().rstrip("\\").strip()
            if token and not token.startswith("&&"):
                packages.add(token)
    return packages


def test_processor_media_binaries_are_installed_in_the_runtime_image():
    assert _binaries_invoked_by_processors() == {"ffprobe", "ffmpeg"}
    assert _packages_wrapped_by_processors() == {"poppler-utils"}
    assert _apt_packages_in_final_stage() == {
        "ffmpeg",
        "poppler-utils",
        "libgomp1",
        "libgl1",
        "libglib2.0-0",
        "curl",
        "unzip",
    }


def test_a_wrapped_binary_is_found_by_its_import_alone(tmp_path):
    (tmp_path / "lazy.py").write_text(
        "def render(path):\n    from pdf2image import convert_from_path\n"
    )
    (tmp_path / "eager.py").write_text("import pdf2image.exceptions\n")
    (tmp_path / "mention.py").write_text('"""Pages render via pdf2image."""\n')
    assert _packages_wrapped_by_processors(tmp_path) == {"poppler-utils"}
    (tmp_path / "lazy.py").unlink()
    (tmp_path / "eager.py").unlink()
    assert _packages_wrapped_by_processors(tmp_path) == set()
