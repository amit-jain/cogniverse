"""Pins on the committed query-path corpus: its items, the bytes of its text
files, the query set's shape, and that every expectation in the query set can
be held against the corpus."""

from __future__ import annotations

import collections
import copy
import hashlib
import http.server
import json
import re
import shutil
import subprocess
import threading
import urllib.error
from pathlib import Path

import httpx
import pytest

from cogniverse_runtime.admin.profile_models import ProfileCreateRequest
from cogniverse_runtime.ingestion_worker.queue import TERMINAL_STATUS_STATES
from tests.e2e import query_path_corpus as corpus
from tests.e2e import query_path_media as media

MANIFEST = media.load_manifest()
QUERIES = json.loads((media.DATA_DIR / "queries.json").read_text())
CONFIG = json.loads(corpus.CONFIG_PATH.read_text())


def _names(key: str) -> list[str]:
    return [entry["name"] for entry in MANIFEST[key]]


class _serve:
    """A local HTTP server answering successive requests with ``replies``."""

    def __init__(self, replies):
        self.agents = []
        pending = list(replies)
        agents = self.agents

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                agents.append(self.headers["User-Agent"])
                status, body = pending.pop(0)
                self.send_response(status)
                if status == 429:
                    self.send_header("Retry-After", "7")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self._server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()


def _squashed(text: str) -> str:
    return re.sub(r"\s+", "", text)


class TestCorpusItems:
    def test_item_names_per_source_are_exact(self):
        assert _names("videos") == [
            "v_-6dz6tBH77I",
            "v_-D1gdv_gQyw",
            "v_-HpCLXdtcas",
            "v_-IMXSEIabMM",
            "v_-MbZ-W0AbN0",
            "v_-cAcA8dO7kA",
            "v_-nl4G-00PtA",
            "v_-pkfcMUIEMo",
            "v_-uJnucdW6DY",
            "v_-vnSFKJNB94",
            "v_basketball_dribbling",
            "v_campfire_night",
            "v_child_dishes",
            "v_curling",
            "v_deadlift_animation",
            "v_dirt_jump_bikes",
            "v_dog_agility",
            "v_field_archery",
            "v_forging",
            "v_gig_rowing",
            "v_horse_jumping",
            "v_ice_rink_fall",
            "v_javelin",
            "v_kayaks",
            "v_kettlebell_jerk",
            "v_kneading_dough",
            "v_montreal_snow_shovels",
            "v_platform_diving_newsreel",
            "v_pole_vault",
            "v_pottery_wheel",
            "v_sculpture_polish",
            "v_shot_put",
            "v_skateboard_rail",
            "v_sledding",
            "v_snow_plow",
            "v_softball",
            "v_street_juggling",
            "v_surfing",
            "v_swimmer_interview",
            "v_tailor_ironing",
            "v_trampette",
        ]
        assert _names("audio") == [
            "a_shovel_advice",
            "a_snow_injuries_report",
            "a_fire_start",
            "a_swimmer_interview",
            "a_dough_instructions",
            "a_archery_remark",
            "a_shot_put_lesson",
            "a_church_bell",
            "a_steam_train",
            "a_recital_applause",
            "a_june_thunder",
            "a_dog_barking",
            "a_rooster",
            "a_keyboard_typing",
            "a_door_knock",
            "a_ambulance",
            "a_rain_garage",
            "a_cat_purr",
            "a_beach_waves",
            "a_bicycle_bell",
            "a_apartment_doorbell",
            "a_wind_chimes",
            "a_small_church_bells",
            "a_tam_tam",
            "a_warning_siren_test",
            "a_car_horn",
            "a_rotary_phone",
            "a_train_passing",
            "a_subway_doors",
            "a_woodland_stream",
            "a_toilet_flush",
            "a_tap_running",
            "a_dripping_faucet",
            "a_kettle_boiling",
            "a_thunder_window",
            "a_dog_whimper",
            "a_puppies_growling",
            "a_cat_angry_meow",
            "a_crow",
            "a_seagulls",
            "a_frog",
            "a_cricket",
            "a_hens",
            "a_typewriter",
            "a_pencil_sketch",
            "a_printer",
            "a_door_close",
            "a_hammering",
            "a_footsteps",
            "a_cheering",
            "a_clapping_rhythm",
            "a_laughter",
            "a_bacon_sizzling",
            "a_fireworks",
            "a_motorcycle_pass",
            "a_car_starting",
            "a_helicopter",
            "a_piano_scale",
            "a_harmonica",
            "a_cough",
            "a_sneeze",
            "a_baby_fussing",
            "a_wall_clock",
            "a_backpack_zipper",
            "a_frame_shatter",
            "a_circular_saw",
        ]
        assert _names("images") == [
            "i_bunny_burrow",
            "i_bunny_flowers",
            "i_bunny_apples",
            "i_bunny_vine",
            "i_dream_old_man",
            "i_dream_walkway",
            "i_dream_doorway",
            "i_dream_green_room",
            "i_blazes_tablet",
            "i_blazes_dragon",
            "i_blazes_title",
            "i_blazes_price",
        ]
        assert _names("pdfs") == [
            "p_events",
            "p_messaging",
            "p_serving_blob_ring_migration",
            "p_web_client",
        ]
        assert _names("notes") == [
            "approval-workflow",
            "argo-workflows",
            "cache",
            "configuration",
            "finetuning",
            "models-and-inference",
            "multi-tenant-ops",
            "persistence-and-backup",
            "routing",
            "search-reranking",
            "synthetic",
            "troubleshooting",
        ]
        assert _names("code") == [
            "argo.py",
            "gateway_agent.py",
            "gliclass.py",
            "orchestrator.py",
            "promotion.py",
            "router_vocabulary.py",
            "search_agent.py",
            "secrets.py",
        ]
        assert _names("wiki") == [
            "w_safety_reel",
            "w_discus_caption",
            "w_fire_clip_rights",
            "w_kickball_music",
            "w_diver_contact",
            "w_polish_advert_tags",
            "w_barbell_coach_note",
            "w_dirtbike_rating",
            "w_kitchen_clip_hidden",
            "w_restore_drill",
            "w_pilot_router_rollout",
            "w_handbook_reranker_trial",
            "w_dead_queue_cause",
            "w_legal_tenant",
            "w_snow_report_origin",
        ]

    def test_committed_text_files_are_the_pinned_bytes_and_nothing_else(self):
        pinned = {
            entry.get("from_text", entry.get("file")): entry["sha256"]
            for key in ("notes", "code", "pdfs")
            for entry in MANIFEST[key]
        }
        on_disk = {
            str(path.relative_to(media.DATA_DIR)): media.sha256_of(path)
            for folder in ("notes", "code", "pdf_text")
            for path in sorted((media.DATA_DIR / folder).iterdir())
        }
        assert on_disk == pinned

    def test_every_download_names_its_licence_and_bytes(self):
        downloads = [
            entry
            for key in ("audio", "images", "pdfs")
            for entry in MANIFEST[key]
            if "url" in entry
        ]
        assert [d["name"] for d in downloads] == _names("audio")[7:]
        videos = [v for v in MANIFEST["videos"] if "url" in v]
        assert [v["name"] for v in videos] == _names("videos")[10:]
        assert {v["license"] for v in videos} == {
            "cc0-1.0",
            "cc-by-2.0",
            "cc-by-3.0",
            "cc-by-sa-2.0-uk",
            "cc-by-sa-2.5",
            "cc-by-sa-2.5-co",
            "cc-by-sa-3.0",
            "cc-by-sa-3.0-nl",
            "cc-by-sa-4.0",
        }
        assert all(re.fullmatch(r"[0-9a-f]{64}", v["sha256"]) for v in videos)
        assert all(
            re.fullmatch(
                r"https://upload\.wikimedia\.org/wikipedia/commons/"
                r"[0-9a-f]/[0-9a-f]{2}/[^/?]+\.(ogv|webm)",
                v["url"],
            )
            and v["page"].startswith("https://commons.wikimedia.org/wiki/File:")
            and v["attribution"] == v["attribution"].strip() != ""
            and v["file"] == v["name"] + ".mkv"
            for v in videos
        )
        assert {d["license"] for d in downloads} == {"cc0-1.0"}
        assert all(re.fullmatch(r"[0-9a-f]{64}", d["sha256"]) for d in downloads)
        assert all(
            re.fullmatch(
                r"https://huggingface\.co/datasets/Fhrozen/FSD50k/resolve/"
                r"[0-9a-f]{40}/clips/dev/\d+\.wav",
                d["url"],
            )
            for d in downloads
        )

    def test_sound_files_are_named_without_describing_their_content(self):
        assert [a["file"] for a in MANIFEST["audio"]] == [
            f"rec_{n:03d}.wav" for n in range(1, 67)
        ]
        assert [a["name"] for a in MANIFEST["audio"] if "from_video" in a] == (
            _names("audio")[:7]
        )

    def test_a_source_with_other_bytes_is_refused(self, tmp_path):
        note = MANIFEST["notes"][0]
        changed = tmp_path / "note.md"
        changed.write_bytes((media.DATA_DIR / note["file"]).read_bytes() + b"\n")
        actual = hashlib.sha256(changed.read_bytes()).hexdigest()
        with pytest.raises(media.CorpusSourceMismatch) as raised:
            media.require_source(changed, note["sha256"], note["name"])
        assert str(raised.value) == (
            f"approval-workflow: {changed} has sha256 {actual}, "
            f"the manifest pins {note['sha256']}"
        )

    def test_an_absent_source_is_refused_by_name(self, tmp_path):
        with pytest.raises(media.CorpusSourceMismatch) as raised:
            media.require_source(tmp_path / "gone.mp4", "0" * 64, "v_gone")
        assert str(raised.value) == f"v_gone: source {tmp_path / 'gone.mp4'} is absent"


class TestQuerySet:
    def test_counts_per_kind_and_source_are_exact(self):
        by_kind = collections.Counter(row["kind"] for row in QUERIES)
        assert dict(by_kind) == {
            "single": 346,
            "look_alike": 48,
            "multi_part": 31,
            "vague": 20,
            "cross_source": 30,
            "keyword": 30,
            "reworded": 30,
            "complex": 30,
        }
        singles = collections.Counter(
            row["source"] for row in QUERIES if row["kind"] == "single"
        )
        assert dict(singles) == {
            "video": 92,
            "document": 38,
            "code": 30,
            "wiki": 30,
            "audio": 132,
            "image": 24,
        }

    def test_ids_and_queries_are_distinct(self):
        assert len({row["id"] for row in QUERIES}) == 565
        assert len({row["query"] for row in QUERIES}) == 565

    def test_every_item_is_the_target_of_a_single_source_query(self):
        targeted = {
            row["expected"][0]["item"] for row in QUERIES if row["kind"] == "single"
        }
        assert targeted == media.item_names(MANIFEST)

    def test_vague_rows_expect_no_item_and_others_expect_some(self):
        assert {len(r["expected"]) for r in QUERIES if r["kind"] == "vague"} == {0}
        assert {len(r["expected"]) for r in QUERIES if r["kind"] == "cross_source"} == {
            2
        }
        assert {len(r["expected"]) for r in QUERIES if r["kind"] == "single"} == {1}

    def test_a_keyword_or_reworded_row_expects_what_its_original_expects(self):
        by_id = {row["id"]: row for row in QUERIES}
        rows = [r for r in QUERIES if r["kind"] in ("keyword", "reworded")]
        assert [
            r["id"]
            for r in rows
            if by_id[r["of"]]["kind"] != "single"
            or (r["source"], r["expected"])
            != (by_id[r["of"]]["source"], by_id[r["of"]]["expected"])
        ] == []
        assert collections.Counter(
            (r["kind"], r["source"]) for r in rows
        ) == collections.Counter(
            {
                ("keyword", "video"): 6,
                ("keyword", "audio"): 5,
                ("keyword", "image"): 4,
                ("keyword", "document"): 5,
                ("keyword", "code"): 5,
                ("keyword", "wiki"): 5,
                ("reworded", "video"): 6,
                ("reworded", "audio"): 5,
                ("reworded", "image"): 4,
                ("reworded", "document"): 5,
                ("reworded", "code"): 4,
                ("reworded", "wiki"): 6,
            }
        )

    def test_a_keyword_row_is_two_or_three_words(self):
        assert {len(r["query"].split()) for r in QUERIES if r["kind"] == "keyword"} == {
            2,
            3,
        }

    def test_a_complex_row_expects_the_items_of_its_two_originals(self):
        by_id = {row["id"]: row for row in QUERIES}
        rows = [r for r in QUERIES if r["kind"] == "complex"]
        assert [
            r["id"]
            for r in rows
            if len(r["of"]) != 2
            or len(set(r["of"])) != 2
            or r["expected"]
            != [
                {"source": by_id[o]["source"], **by_id[o]["expected"][0]}
                for o in r["of"]
            ]
            or r["sources"] != [e["source"] for e in r["expected"]]
        ] == []

    def test_cross_source_rows_name_two_different_sources(self):
        rows = [r for r in QUERIES if r["kind"] == "cross_source"]
        assert all(
            r["sources"] == [e["source"] for e in r["expected"]]
            and len(set(r["sources"])) == 2
            for r in rows
        )

    def test_every_expectation_holds_against_the_corpus(self):
        assert media.expectation_problems(QUERIES, MANIFEST) == []


class TestExpectationCheckGoesRed:
    @pytest.fixture
    def data_copy(self, tmp_path):
        target = tmp_path / "query_path"
        shutil.copytree(media.DATA_DIR, target)
        return target

    def test_a_passage_copied_into_a_second_note(self, data_copy):
        with (data_copy / "notes" / "cache.md").open("a") as handle:
            handle.write("\nThe router pod's limit is 4224Mi.\n")
        assert media.expectation_problems(QUERIES, MANIFEST, data_copy) == [
            "N01: '4224Mi' is in ['cache', 'models-and-inference'], "
            "not only models-and-inference",
            "X24: '4224Mi' is in ['cache', 'models-and-inference'], "
            "not only models-and-inference",
            "M09: '4224Mi' is in ['cache', 'models-and-inference'], "
            "not only models-and-inference",
            "K16: '4224Mi' is in ['cache', 'models-and-inference'], "
            "not only models-and-inference",
            "Q16: '4224Mi' is in ['cache', 'models-and-inference'], "
            "not only models-and-inference",
        ]

    def test_a_passage_removed_from_its_note(self, data_copy):
        note = data_copy / "notes" / "persistence-and-backup.md"
        note.write_text(note.read_text().replace("same failure domain", "same place"))
        assert media.expectation_problems(QUERIES, MANIFEST, data_copy) == [
            "N03: 'same failure domain' is in [], not only persistence-and-backup",
            "R17: 'same failure domain' is in [], not only persistence-and-backup",
            "Q13: 'same failure domain' is in [], not only persistence-and-backup",
        ]

    def test_a_code_anchor_that_occurs_twice(self, data_copy):
        with (data_copy / "code" / "promotion.py.txt").open("a") as handle:
            handle.write("\ndef decide_promotion():\n    pass\n")
        assert media.expectation_problems(QUERIES, MANIFEST, data_copy) == [
            "C04: 'def decide_promotion' occurs 2 times in promotion.py",
            "X27: 'def decide_promotion' occurs 2 times in promotion.py",
            "K23: 'def decide_promotion' occurs 2 times in promotion.py",
            "R21: 'def decide_promotion' occurs 2 times in promotion.py",
            "Q21: 'def decide_promotion' occurs 2 times in promotion.py",
        ]

    def test_an_item_dropped_from_the_manifest(self):
        manifest = copy.deepcopy(MANIFEST)
        manifest["audio"] = [a for a in manifest["audio"] if a["name"] != "a_rooster"]
        assert media.expectation_problems(QUERIES, manifest) == [
            "A17: a_rooster is not in the corpus",
            "A18: a_rooster is not in the corpus",
            "L40: a_rooster is not in the corpus",
            "K10: a_rooster is not in the corpus",
        ]


class TestRenderedPdfs:
    def test_a_page_of_text_round_trips_through_the_text_layer(self, tmp_path):
        out = tmp_path / "one.pdf"
        text = "First line (with brackets)\n\nback\\slash and a second paragraph"
        assert media.render_pdf(text, out) == 1
        assert media.pdf_page_count(out) == 1
        # An empty line draws nothing, so the text layer does not carry it.
        assert media.pdf_text(out).splitlines() == [
            "First line (with brackets)",
            "back\\slash and a second paragraph",
        ]

    def test_rendering_depends_on_the_text_alone(self, tmp_path):
        media.render_pdf("same text\n" * 80, tmp_path / "a.pdf")
        media.render_pdf("same text\n" * 80, tmp_path / "b.pdf")
        assert (tmp_path / "a.pdf").read_bytes() == (tmp_path / "b.pdf").read_bytes()
        assert media.pdf_page_count(tmp_path / "a.pdf") == 2

    def test_text_longer_than_a_page_breaks_at_the_line_limit(self):
        pages = media.pdf_page_lines("\n".join(f"line {n}" for n in range(120)))
        assert [len(page) for page in pages] == [52, 52, 16]
        assert pages[1][0] == "line 52"

    def test_corpus_pdfs_have_the_pinned_page_counts(self, tmp_path):
        media.render_pdfs(tmp_path, MANIFEST)
        assert {
            pdf["name"]: media.pdf_page_count(tmp_path / pdf["file"])
            for pdf in MANIFEST["pdfs"]
        } == {
            "p_events": 8,
            "p_messaging": 8,
            "p_serving_blob_ring_migration": 2,
            "p_web_client": 3,
        }

    def test_every_expected_pdf_passage_survives_rendering(self, tmp_path):
        media.render_pdfs(tmp_path, MANIFEST)
        files = {pdf["name"]: tmp_path / pdf["file"] for pdf in MANIFEST["pdfs"]}
        extracted = {
            name: _squashed(media.pdf_text(path)) for name, path in files.items()
        }
        expected = [
            (row["id"], e["item"], e["must_contain"])
            for row in QUERIES
            for e in row["expected"]
            if e["item"] in files and "must_contain" in e
        ]
        assert [row_id for row_id, _, _ in expected] == [
            "P01",
            "P02",
            "P03",
            "P04",
            "P05",
            "P06",
            "P07",
            "P08",
            "X18",
            "M31",
            "M31",
            "K19",
            "R20",
            "Q24",
            "Q24",
            "Q25",
            "Q25",
        ]
        assert [
            row_id
            for row_id, item, passage in expected
            if _squashed(passage) not in extracted[item]
        ] == []


class TestCacheCheck:
    @pytest.fixture
    def pdf_manifest(self):
        return {**MANIFEST, "videos": [], "audio": [], "images": []}

    def test_a_built_cache_matches(self, tmp_path, pdf_manifest):
        media.render_pdfs(tmp_path, pdf_manifest)
        assert list(media.problems(tmp_path, pdf_manifest)) == []

    def test_a_missing_item_a_stray_file_and_a_wrong_page_count(
        self, tmp_path, pdf_manifest
    ):
        media.render_pdfs(tmp_path, pdf_manifest)
        (tmp_path / "p_web_client.pdf").unlink()
        (tmp_path / "left_over.wav").write_bytes(b"")
        media.render_pdf("one page", tmp_path / "p_events.pdf")
        assert list(media.problems(tmp_path, pdf_manifest)) == [
            "p_web_client: p_web_client.pdf is absent",
            "left_over.wav: not in the manifest",
            "p_events: has 1 pages, the manifest says 8",
        ]


class TestOpenVideos:
    @pytest.fixture
    def webm(self, tmp_path):
        out = tmp_path / "clip.webm"
        media._ffmpeg(
            *("-f", "lavfi", "-i", "testsrc=duration=2:size=64x48:rate=5"),
            *("-f", "lavfi", "-i", "sine=frequency=440:duration=2"),
            *("-c:v", "libvpx", "-c:a", "libvorbis", "-metadata", "title=kept"),
            str(out),
        )
        return out

    @staticmethod
    def _probe(path):
        out = subprocess.run(
            [
                *("ffprobe", "-v", "error", "-of", "json", "-show_entries"),
                "format=format_name:format_tags=title:stream=codec_name",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(out.stdout)

    @staticmethod
    def _packets(path):
        out = subprocess.run(
            [
                *("ffmpeg", "-v", "error", "-i", str(path)),
                *("-c", "copy", "-f", "md5", "-"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout

    def test_repackaging_keeps_the_streams_and_drops_the_tags(self, webm, tmp_path):
        out = tmp_path / "clip.mkv"
        media.repackage_video(webm, out)
        assert self._probe(webm)["format"]["tags"] == {"title": "kept"}
        probed = self._probe(out)
        assert [s["codec_name"] for s in probed["streams"]] == ["vp8", "vorbis"]
        assert probed["format"]["format_name"] == "matroska,webm"
        assert probed["format"].get("tags", {}) == {}
        assert self._packets(out) == self._packets(webm)

    def test_repackaging_twice_writes_the_same_bytes(self, webm, tmp_path):
        media.repackage_video(webm, tmp_path / "a.mkv")
        media.repackage_video(webm, tmp_path / "b.mkv")
        assert (tmp_path / "a.mkv").read_bytes() == (tmp_path / "b.mkv").read_bytes()

    def _manifest(self, webm, duration_s):
        video = {
            "name": "v_clip",
            "file": "v_clip.mkv",
            "url": "http://127.0.0.1:9/clip.webm",
            "sha256": media.sha256_of(webm),
            "duration_s": duration_s,
        }
        return {
            **MANIFEST,
            "videos": [video],
            "still_sources": [],
            "audio": [],
            "images": [],
            "pdfs": [],
        }

    def test_a_cached_download_is_repackaged_without_fetching(self, webm, tmp_path):
        lasts = media.media_duration_s(webm)
        manifest = self._manifest(webm, lasts)
        cache = tmp_path / "cache"
        source = media.open_video_source(manifest["videos"][0], cache)
        assert source == cache / "sources" / "v_clip.webm"
        source.parent.mkdir(parents=True)
        shutil.copyfile(webm, source)
        media.build(cache, manifest)
        assert sorted(p.name for p in cache.iterdir()) == ["sources", "v_clip.mkv"]
        assert list(media.problems(cache, manifest)) == []
        built = media.media_duration_s(cache / "v_clip.mkv")
        assert list(media.problems(cache, self._manifest(webm, lasts + 1))) == [
            f"v_clip: lasts {built:.3f}s, the manifest says {lasts + 1}s"
        ]

    def test_a_sound_clip_is_cut_from_a_repackaged_download(self, webm, tmp_path):
        manifest = self._manifest(webm, media.media_duration_s(webm))
        manifest["audio"] = [
            {
                "name": "a_clip",
                "file": "rec_001.wav",
                "from_video": "v_clip",
                "duration_s": 2.0,
            }
        ]
        cache = tmp_path / "cache"
        source = media.open_video_source(manifest["videos"][0], cache)
        source.parent.mkdir(parents=True)
        shutil.copyfile(webm, source)
        media.build(cache, manifest)
        assert sorted(p.name for p in cache.iterdir()) == [
            "rec_001.wav",
            "sources",
            "v_clip.mkv",
        ]
        probed = json.loads(
            subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_name,sample_rate,channels",
                    "-of",
                    "json",
                    str(cache / "rec_001.wav"),
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        assert probed["streams"] == [
            {
                "codec_name": "pcm_s16le",
                "sample_rate": str(media.AUDIO_RATE_HZ),
                "channels": 1,
            }
        ]
        lasts = media.media_duration_s(cache / "rec_001.wav")
        assert abs(lasts - media.media_duration_s(webm)) < 0.05
        manifest["audio"][0]["duration_s"] = lasts
        assert list(media.problems(cache, manifest)) == []

    def test_a_still_cut_from_a_blank_moment_is_named(self, webm, tmp_path):
        from PIL import Image

        manifest = self._manifest(webm, 2.0)
        manifest["videos"] = []
        cache = tmp_path / "cache"
        cache.mkdir()
        manifest["images"] = [
            {"name": name, "file": f"{name}.png", "at_s": at_s, "size": [64, 48]}
            for name, at_s in (("i_fade", 0.5), ("i_dim", 3.0), ("i_scene", 9.0))
        ]
        for name, grey in (("i_fade", 3), ("i_dim", 10), ("i_scene", 120)):
            Image.new("RGB", (64, 48), (grey, grey, grey)).save(cache / f"{name}.png")
        assert media.MIN_STILL_BRIGHTNESS == 10.0
        assert list(media.problems(cache, manifest)) == [
            "i_fade: mean brightness 3.0 of 255 is below 10.0; at 0.5s the "
            "source shows no picture"
        ]

    def test_a_download_with_other_bytes_is_refused(self, webm, tmp_path):
        manifest = self._manifest(webm, 2.0)
        manifest["videos"][0]["sha256"] = "0" * 64
        served = _serve([(200, webm.read_bytes())])
        manifest["videos"][0]["url"] = f"{served.url}/clip.webm"
        with served, pytest.raises(media.CorpusSourceMismatch) as raised:
            media.build(tmp_path / "cache", manifest)
        assert str(raised.value) == (
            f"v_clip: {tmp_path / 'cache/sources/v_clip.webm'} has sha256 "
            f"{media.sha256_of(webm)}, the manifest pins {'0' * 64}"
        )
        assert not (tmp_path / "cache/v_clip.mkv").exists()


class TestDownloadRateLimit:
    def test_a_rate_limited_download_is_retried_after_the_stated_wait(
        self, tmp_path, monkeypatch
    ):
        waits = []
        monkeypatch.setattr(media.time, "sleep", waits.append)
        served = _serve([(429, b""), (429, b""), (200, b"the bytes")])
        with served:
            media._download(f"{served.url}/x", tmp_path / "x")
        assert (tmp_path / "x").read_bytes() == b"the bytes"
        assert waits == [7.0, 7.0]
        assert served.agents == [media.DOWNLOAD_USER_AGENT] * 3

    def test_a_host_that_keeps_refusing_raises_and_writes_nothing(
        self, tmp_path, monkeypatch
    ):
        waits = []
        monkeypatch.setattr(media.time, "sleep", waits.append)
        served = _serve([(429, b"")] * media.DOWNLOAD_ATTEMPTS)
        with served, pytest.raises(urllib.error.HTTPError) as raised:
            media._download(f"{served.url}/x", tmp_path / "x")
        assert raised.value.code == 429
        assert waits == [7.0] * (media.DOWNLOAD_ATTEMPTS - 1)
        assert not (tmp_path / "x").exists()

    def test_any_other_refusal_raises_at_once(self, tmp_path, monkeypatch):
        waits = []
        monkeypatch.setattr(media.time, "sleep", waits.append)
        served = _serve([(503, b""), (200, b"late")])
        with served, pytest.raises(urllib.error.HTTPError) as raised:
            media._download(f"{served.url}/x", tmp_path / "x")
        assert raised.value.code == 503
        assert waits == []


class TestTenantItems:
    def test_each_source_uploads_under_the_configured_profile(self):
        profiles = CONFIG["backend"]["profiles"]
        chosen = corpus.source_profiles(CONFIG)
        assert set(chosen) == {"video", "audio", "image", "document", "code"}
        assert {source: profiles[name]["type"] for source, name in chosen.items()} == {
            source: source for source in chosen
        }
        defaults = CONFIG["backend"]["default_profiles"]
        assert chosen["video"] == defaults["video"]["profile"]
        assert chosen["audio"] == defaults["audio"]["profile"]
        assert chosen["image"] == defaults["image"]["profile"]
        assert chosen["code"] == defaults["code"]["profile"]
        assert [chosen["document"]] == defaults["document"]["beside"]

    def test_the_notes_tenant_holds_the_notes_and_nothing_else(self):
        local = corpus.local_media(MANIFEST, Path("/cache"))
        items = corpus.corpus_items(MANIFEST, local, CONFIG)
        assert set(items) == {corpus.TENANT_MIXED, corpus.TENANT_NOTES}
        notes = items[corpus.TENANT_NOTES]
        assert [item.name for item in notes] == _names("notes")
        assert {item.source for item in notes} == {"document"}
        assert corpus.tenant_base_schemas(CONFIG, ("document",)) == [
            "document_text_embeddinggemma2_sv"
        ]

    def test_the_mixed_tenant_holds_every_uploaded_item_once(self):
        local = corpus.local_media(MANIFEST, Path("/cache"))
        mixed = corpus.corpus_items(MANIFEST, local, CONFIG)[corpus.TENANT_MIXED]
        assert collections.Counter(item.source for item in mixed) == {
            "video": 41,
            "image": 12,
            "audio": 66,
            "code": 8,
            "document": 16,
        }
        assert sorted(item.name for item in mixed) == sorted(
            media.item_names(MANIFEST) - set(_names("wiki"))
        )
        assert sorted(i.upload_name for i in mixed if i.source == "code") == _names(
            "code"
        )


class TestImageDescriptions:
    NAMED = (
        "type",
        "description",
        "schema_name",
        "embedding_model",
        "strategies",
        "embedding_type",
        "model_loader",
        "schema_config",
    )

    @pytest.mark.parametrize(
        "name",
        sorted(
            n for n, p in CONFIG["backend"]["profiles"].items() if p["type"] == "image"
        ),
    )
    def test_the_tenant_copy_carries_every_key_of_the_shipped_profile(self, name):
        config = copy.deepcopy(CONFIG)
        config["backend"]["default_profiles"]["image"] = {"profile": name}
        shipped = config["backend"]["profiles"][name]
        posted = []

        def answer(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(404, json={"detail": "not found"})
            posted.append(json.loads(request.content))
            return httpx.Response(201, json={})

        client = httpx.Client(
            base_url="http://runtime", transport=httpx.MockTransport(answer)
        )
        assert corpus.ensure_image_descriptions(client, "qp:mixed", config) is None
        named = set(self.NAMED) | {"pipeline_config"}
        assert posted == [
            {
                "profile_name": name,
                "tenant_id": "qp:mixed",
                **{key: shipped[key] for key in self.NAMED},
                "pipeline_config": {
                    **shipped["pipeline_config"],
                    "generate_descriptions": True,
                },
                "extra_config": {
                    key: value for key, value in shipped.items() if key not in named
                },
                "deploy_schema": False,
            }
        ]
        accepted = ProfileCreateRequest(**posted[0])
        assert accepted.model_dump(mode="json", exclude_unset=True) == posted[0]


class TestWaitingForUploads:
    @staticmethod
    def _client(states: dict[str, dict]) -> httpx.Client:
        def answer(request: httpx.Request) -> httpx.Response:
            ingest_id = request.url.path.split("/")[2]
            return httpx.Response(200, json=states[ingest_id])

        return httpx.Client(
            base_url="http://runtime", transport=httpx.MockTransport(answer)
        )

    def test_returns_once_every_ingest_is_complete(self):
        client = self._client({"a": {"state": "complete"}, "b": {"state": "complete"}})
        assert corpus.wait_for_uploads(client, {"x": "a", "y": "b"}, 5.0) is None

    @pytest.mark.parametrize("state", sorted(TERMINAL_STATUS_STATES - {"complete"}))
    def test_an_ingest_that_ends_any_other_way_is_named(self, state):
        latest = {"state": state, "error": "fed 7 of 12 documents"}
        client = self._client(
            {"a": {"state": "complete"}, "b": {"state": state, "latest": latest}}
        )
        with pytest.raises(corpus.CorpusSeedingFailed) as raised:
            corpus.wait_for_uploads(client, {"x": "a", "y": "b"}, 5.0)
        assert str(raised.value) == f"y: ended {state}: {latest}"

    def test_an_ingest_still_running_at_the_deadline_is_named(self):
        client = self._client({"a": {"state": "running"}})
        with pytest.raises(corpus.CorpusSeedingFailed) as raised:
            corpus.wait_for_uploads(client, {"x": "a"}, 0.0)
        assert str(raised.value) == "not complete after 0s: ['x']"
