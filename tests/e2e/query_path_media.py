"""Builds, checks and publishes the query-path test corpus media.

The committed manifest names every item and pins every source by sha256.
Nothing this module writes is committed: ``build`` fills a local cache from
the sample videos and the manifest's open-licence downloads (videos are
repackaged into a container the product accepts), ``publish``
copies the cache to the cluster's object store, and the test fixture reads
it back from there.

    uv run python -m tests.e2e.query_path_media build
    uv run python -m tests.e2e.query_path_media verify
    uv run python -m tests.e2e.query_path_media publish
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import textwrap
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Iterator

DATA_DIR = Path(__file__).parent / "data" / "query_path"
MANIFEST = DATA_DIR / "manifest.json"
SAMPLE_VIDEOS = Path(__file__).parents[2] / "data/testset/evaluation/sample_videos"
DEFAULT_CACHE = Path.home() / ".cache/cogniverse/query_path_media"
MIRROR_PREFIX = "query-path-corpus/"
DOWNLOAD_USER_AGENT = "query-path-corpus-builder/1.0"
DOWNLOAD_ATTEMPTS = 4
DOWNLOAD_RETRY_S = 120.0
SOURCES_DIR = "sources"

AUDIO_RATE_HZ = 16000
STILL_WIDTH = 640
# A still darker than this is a fade or a blank frame, which no query can describe.
MIN_STILL_BRIGHTNESS = 10.0
PDF_PAGE = (612, 792)
PDF_MARGIN = 54
PDF_FONT_SIZE = 10
PDF_LEADING = 13
PDF_WRAP_COLUMNS = 92


class CorpusSourceMismatch(Exception):
    """A source file is absent or its bytes are not the ones the manifest pins."""


def load_manifest(path: Path = MANIFEST) -> dict[str, Any]:
    return json.loads(path.read_text())


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require_source(path: Path, sha256: str, name: str) -> Path:
    if not path.is_file():
        raise CorpusSourceMismatch(f"{name}: source {path} is absent")
    actual = sha256_of(path)
    if actual != sha256:
        raise CorpusSourceMismatch(
            f"{name}: {path} has sha256 {actual}, the manifest pins {sha256}"
        )
    return path


def cache_files(manifest: dict[str, Any]) -> dict[str, str]:
    """Item name -> file name in the cache, for every media item."""
    files = {v["name"]: v["file"] for v in manifest["videos"]}
    files.update({a["name"]: a["file"] for a in manifest["audio"]})
    files.update({i["name"]: i["file"] for i in manifest["images"]})
    files.update({p["name"]: p["file"] for p in manifest["pdfs"]})
    return files


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-nostdin", *args],
        check=True,
        capture_output=True,
    )


def media_duration_s(path: Path) -> float:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(out.stdout.strip())


def extract_audio(video: Path, out: Path) -> None:
    _ffmpeg(
        "-i",
        str(video),
        "-vn",
        "-map_metadata",
        "-1",
        "-ac",
        "1",
        "-ar",
        str(AUDIO_RATE_HZ),
        "-c:a",
        "pcm_s16le",
        "-bitexact",
        str(out),
    )


def extract_still(video: Path, at_s: float, out: Path) -> None:
    _ffmpeg(
        "-ss",
        f"{at_s:.3f}",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-vf",
        f"scale={STILL_WIDTH}:-2",
        "-map_metadata",
        "-1",
        "-bitexact",
        str(out),
    )


def repackage_video(source: Path, out: Path) -> None:
    """Copy the first video and audio streams of ``source`` into ``out``'s
    container without re-encoding."""
    _ffmpeg(
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c",
        "copy",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        str(out),
    )


def pdf_page_lines(text: str) -> list[list[str]]:
    """``text`` wrapped to the page's column width and split into pages."""
    lines: list[str] = []
    for raw in text.splitlines():
        wrapped = textwrap.wrap(
            raw.expandtabs(4),
            PDF_WRAP_COLUMNS,
            replace_whitespace=False,
            drop_whitespace=False,
        )
        lines.extend(wrapped or [""])
    per_page = (PDF_PAGE[1] - 2 * PDF_MARGIN) // PDF_LEADING
    return [lines[i : i + per_page] for i in range(0, len(lines), per_page)] or [[]]


def _pdf_string(line: str) -> bytes:
    encoded = line.encode("cp1252", errors="replace")
    for char in (b"\\", b"(", b")"):
        encoded = encoded.replace(char, b"\\" + char)
    return b"(" + encoded + b")"


def render_pdf(text: str, out: Path) -> int:
    """Write ``text`` as a PDF of fixed page size, font and margins, with a
    text layer. Returns the page count. The bytes depend on ``text`` alone."""
    pages = pdf_page_lines(text)
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier "
        b"/Encoding /WinAnsiEncoding >>",
    ]
    kids = []
    for lines in pages:
        body = [
            b"BT",
            b"/F1 %d Tf" % PDF_FONT_SIZE,
            b"%d TL" % PDF_LEADING,
            b"%d %d Td" % (PDF_MARGIN, PDF_PAGE[1] - PDF_MARGIN - PDF_FONT_SIZE),
        ]
        body += [_pdf_string(line) + b" Tj T*" for line in lines]
        body.append(b"ET")
        stream = zlib.compress(b"\n".join(body), 9)
        content_id = len(objects) + 2
        kids.append(len(objects) + 1)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>"
            % (*PDF_PAGE, content_id)
        )
        objects.append(
            b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(stream)
            + stream
            + b"\nendstream"
        )
    objects[1] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (
        len(kids),
        b" ".join(b"%d 0 R" % kid for kid in kids),
    )
    blob = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(blob))
        blob += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
    xref = len(blob)
    blob += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    blob += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    blob += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    out.write_bytes(bytes(blob))
    return len(pages)


def _download(url: str, out: Path) -> None:
    """Fetch ``url`` into ``out``, waiting out a rate limit as the host asks."""
    request = urllib.request.Request(url, headers={"User-Agent": DOWNLOAD_USER_AGENT})
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                out.write_bytes(response.read())
            return
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(float(exc.headers.get("Retry-After", DOWNLOAD_RETRY_S)))


def _fetch_open_item(item: dict[str, Any], out: Path) -> Path:
    if not (out.is_file() and sha256_of(out) == item["sha256"]):
        _download(item["url"], out)
    return require_source(out, item["sha256"], item["name"])


def open_video_source(video: dict[str, Any], cache: Path) -> Path:
    """Where the download an open-licence video is repackaged from is kept."""
    return cache / SOURCES_DIR / (video["name"] + Path(video["url"]).suffix)


def render_pdfs(
    cache: Path, manifest: dict[str, Any], data_dir: Path = DATA_DIR
) -> None:
    for pdf in manifest["pdfs"]:
        source = require_source(data_dir / pdf["from_text"], pdf["sha256"], pdf["name"])
        render_pdf(source.read_text(), cache / pdf["file"])


def build(cache: Path, manifest: dict[str, Any]) -> None:
    """Fill ``cache`` with every media item. Each source is checked against
    its pinned sha256 before anything is derived from it."""
    (cache / SOURCES_DIR).mkdir(parents=True, exist_ok=True)
    sources = {}
    for video in manifest["videos"] + manifest["still_sources"]:
        if "url" not in video:
            sources[video["name"]] = require_source(
                SAMPLE_VIDEOS / video["file"], video["sha256"], video["name"]
            )
    for video in manifest["videos"]:
        if "url" in video:
            repackage_video(
                _fetch_open_item(video, open_video_source(video, cache)),
                cache / video["file"],
            )
            sources[video["name"]] = cache / video["file"]
        else:
            (cache / video["file"]).write_bytes(sources[video["name"]].read_bytes())
    for audio in manifest["audio"]:
        if "from_video" in audio:
            extract_audio(sources[audio["from_video"]], cache / audio["file"])
        else:
            _fetch_open_item(audio, cache / audio["file"])
    for image in manifest["images"]:
        if "from_video" in image:
            extract_still(
                sources[image["from_video"]], image["at_s"], cache / image["file"]
            )
        else:
            _fetch_open_item(image, cache / image["file"])
    render_pdfs(cache, manifest)


def pdf_page_count(path: Path) -> int:
    from PyPDF2 import PdfReader

    return len(PdfReader(str(path)).pages)


def pdf_text(path: Path) -> str:
    from PyPDF2 import PdfReader

    return "\n".join(page.extract_text() for page in PdfReader(str(path)).pages)


def problems(cache: Path, manifest: dict[str, Any]) -> Iterator[str]:
    """What in ``cache`` differs from the manifest; empty when it matches."""
    from PIL import Image, ImageStat

    expected = cache_files(manifest)
    for name, file in expected.items():
        if not (cache / file).is_file():
            yield f"{name}: {file} is absent"
    present = {p.name for p in cache.iterdir() if p.is_file()}
    for extra in sorted(present - set(expected.values())):
        yield f"{extra}: not in the manifest"
    repackaged = [v for v in manifest["videos"] if "url" in v]
    for item in [v for v in manifest["videos"] if "url" not in v] + [
        i for kind in ("audio", "images", "pdfs") for i in manifest[kind] if "url" in i
    ]:
        path = cache / item["file"]
        if path.is_file() and sha256_of(path) != item["sha256"]:
            yield f"{item['name']}: sha256 differs from the manifest"
    for clip in repackaged + manifest["audio"]:
        path = cache / clip["file"]
        if path.is_file():
            duration = media_duration_s(path)
            if abs(duration - clip["duration_s"]) > 0.05:
                yield (
                    f"{clip['name']}: lasts {duration:.3f}s, "
                    f"the manifest says {clip['duration_s']}s"
                )
    for image in manifest["images"]:
        path = cache / image["file"]
        if path.is_file():
            with Image.open(path) as opened:
                if list(opened.size) != image["size"]:
                    yield (
                        f"{image['name']}: is {list(opened.size)}, "
                        f"the manifest says {image['size']}"
                    )
                brightness = ImageStat.Stat(opened.convert("L")).mean[0]
                if brightness < MIN_STILL_BRIGHTNESS:
                    yield (
                        f"{image['name']}: mean brightness {brightness:.1f} of 255 "
                        f"is below {MIN_STILL_BRIGHTNESS}; at {image['at_s']}s the "
                        f"source shows no picture"
                    )
    for pdf in manifest["pdfs"]:
        path = cache / pdf["file"]
        if path.is_file() and pdf_page_count(path) != pdf["pages"]:
            yield (
                f"{pdf['name']}: has {pdf_page_count(path)} pages, "
                f"the manifest says {pdf['pages']}"
            )


def publish(cache: Path, manifest: dict[str, Any], s3: Any, bucket: str) -> list[str]:
    """Copy the checked cache to ``bucket``; returns the keys written."""
    found = list(problems(cache, manifest))
    if found:
        raise CorpusSourceMismatch(
            "cache does not match the manifest: " + "; ".join(found)
        )
    keys = []
    for file in sorted(cache_files(manifest).values()):
        key = MIRROR_PREFIX + file
        s3.upload_file(str(cache / file), bucket, key)
        keys.append(key)
    return keys


def fetch_mirror(
    manifest: dict[str, Any], s3: Any, bucket: str, into: Path
) -> dict[str, Path]:
    """Item name -> local file read from the mirror. Raises naming the first
    object the mirror lacks."""
    from botocore.exceptions import ClientError

    into.mkdir(parents=True, exist_ok=True)
    local = {}
    for name, file in sorted(cache_files(manifest).items()):
        key = MIRROR_PREFIX + file
        try:
            s3.download_file(bucket, key, str(into / file))
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchKey"):
                raise FileNotFoundError(
                    f"corpus mirror s3://{bucket}/{key} is absent; run "
                    "`python -m tests.e2e.query_path_media publish`"
                ) from exc
            raise
        local[name] = into / file
    return local


def text_items(manifest: dict[str, Any], data_dir: Path = DATA_DIR) -> dict[str, str]:
    """Item name -> text, for every item an answer passage can come from:
    notes, wiki pages and the texts the PDFs are rendered from."""
    texts = {n["name"]: (data_dir / n["file"]).read_text() for n in manifest["notes"]}
    texts.update({w["name"]: w["answer"] for w in manifest["wiki"]})
    texts.update(
        {p["name"]: (data_dir / p["from_text"]).read_text() for p in manifest["pdfs"]}
    )
    return texts


def code_items(manifest: dict[str, Any], data_dir: Path = DATA_DIR) -> dict[str, str]:
    return {c["name"]: (data_dir / c["file"]).read_text() for c in manifest["code"]}


def item_names(manifest: dict[str, Any]) -> set[str]:
    return {
        entry["name"]
        for key in ("videos", "audio", "images", "pdfs", "notes", "code", "wiki")
        for entry in manifest[key]
    }


def expectation_problems(
    queries: list[dict[str, Any]], manifest: dict[str, Any], data_dir: Path = DATA_DIR
) -> list[str]:
    """Expectations a test could not hold a search to: an item the corpus
    lacks, a passage that is not in exactly its one item, a code anchor that
    is not in its file exactly once."""
    names = item_names(manifest)
    texts = text_items(manifest, data_dir)
    code = code_items(manifest, data_dir)
    found = []
    for row in queries:
        for expected in row["expected"]:
            item = expected["item"]
            if item not in names:
                found.append(f"{row['id']}: {item} is not in the corpus")
                continue
            passage = expected.get("must_contain")
            if passage is not None:
                holders = sorted(n for n, text in texts.items() if passage in text)
                if holders != [item]:
                    found.append(
                        f"{row['id']}: {passage!r} is in {holders}, not only {item}"
                    )
            anchor = expected.get("unit")
            if anchor is not None and code[item].count(anchor) != 1:
                found.append(
                    f"{row['id']}: {anchor!r} occurs "
                    f"{code[item].count(anchor)} times in {item}"
                )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "verify", "publish"))
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    manifest = load_manifest()
    if args.action == "build":
        build(args.cache, manifest)
    found = list(problems(args.cache, manifest))
    if found:
        raise SystemExit("\n".join(found))
    if args.action == "publish":
        from tests.e2e.query_path_corpus import mirror_store

        with mirror_store() as (s3, bucket):
            for key in publish(args.cache, manifest, s3, bucket):
                print(key)
    print(f"{len(cache_files(manifest))} items match the manifest in {args.cache}")


if __name__ == "__main__":
    main()
