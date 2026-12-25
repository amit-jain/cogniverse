"""Unit tests for ``ConfigUtils`` LM-key resolution.

Agents build their per-tenant DSPy LM from ``llm_model`` / ``llm_base_url`` /
``llm_api_key``. These resolve from config.json's complete ``llm_config.primary``
(model + in-cluster api_base + no-auth key) so litellm targets the in-cluster
endpoint; they fall back to the piecemeal system config only when primary is
unavailable.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pytest

from cogniverse_foundation.config.unified_config import (
    BackendConfig,
    LLMConfig,
    LLMEndpointConfig,
    SystemConfig,
)
from cogniverse_foundation.config.utils import ConfigUtils, get_config
from tests.utils.memory_store import InMemoryConfigStore


def _utils(system_config: SystemConfig) -> ConfigUtils:
    cu = ConfigUtils("acme:acme", config_manager=MagicMock())
    cu._system_config = system_config  # pin lazy system config (no backend)
    return cu


class TestBackendDefaultProfiles:
    @staticmethod
    def _profile(name: str) -> dict:
        return {
            "type": "video",
            "schema_name": name,
            "strategies": {"segmentation": {"class": "Frames"}},
        }

    def test_backend_config_serializes_default_profiles_exactly(self):
        config = BackendConfig(
            tenant_id="acme:video",
            default_profiles={
                "video": {"profile": "video_acme", "strategy": "hybrid"},
                "image": {"profile": "image_shared"},
            },
        )

        encoded = config.to_dict()
        decoded = BackendConfig.from_dict(encoded)

        assert encoded["default_profiles"] == {
            "video": {"profile": "video_acme", "strategy": "hybrid"},
            "image": {"profile": "image_shared"},
        }
        assert decoded.default_profiles == encoded["default_profiles"]

    def test_two_tenant_defaults_round_trip_and_override_system_selection(
        self, tmp_path, monkeypatch
    ):
        from cogniverse_foundation.config import utils as utils_mod
        from cogniverse_foundation.config.manager import ConfigManager

        profiles = {
            name: self._profile(name)
            for name in ("video_system", "video_alpha", "video_beta")
        }
        config_file = tmp_path / "config.json"
        config_file.write_text(
            json.dumps(
                {
                    "backend": {
                        "type": "vespa",
                        "url": "http://localhost",
                        "port": 8080,
                        "profiles": profiles,
                        "default_profiles": {
                            "video": {"profile": "video_system"},
                            "image": {"profile": "image_shared"},
                        },
                    }
                }
            )
        )
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(config_file))
        utils_mod._JSON_CONFIG_CACHE.clear()
        store = InMemoryConfigStore()
        writer = ConfigManager(store=store)
        writer.set_backend_config(
            BackendConfig(
                tenant_id="alpha:alpha",
                default_profiles={"video": {"profile": "video_alpha"}},
            )
        )
        writer.set_backend_config(
            BackendConfig(
                tenant_id="beta:beta",
                default_profiles={"video": {"profile": "video_beta"}},
            )
        )

        reader = ConfigManager(store=store)
        alpha_stored = reader.get_backend_config("alpha:alpha")
        beta_stored = reader.get_backend_config("beta:beta")
        alpha_merged = ConfigUtils("alpha:alpha", reader).get("backend")
        beta_merged = ConfigUtils("beta:beta", reader).get("backend")

        assert alpha_stored.default_profiles == {"video": {"profile": "video_alpha"}}
        assert beta_stored.default_profiles == {"video": {"profile": "video_beta"}}
        assert alpha_merged["default_profiles"] == {
            "video": {"profile": "video_alpha"},
            "image": {"profile": "image_shared"},
        }
        assert beta_merged["default_profiles"] == {
            "video": {"profile": "video_beta"},
            "image": {"profile": "image_shared"},
        }

    def test_concurrent_tenant_default_round_trips_do_not_bleed(self):
        from cogniverse_foundation.config.manager import ConfigManager

        store = InMemoryConfigStore()
        manager = ConfigManager(store=store)
        ready = threading.Barrier(2)

        def write_and_read(tenant: str, profile: str) -> tuple[str, dict]:
            ready.wait(timeout=5)
            manager.set_backend_config(
                BackendConfig(
                    tenant_id=tenant,
                    default_profiles={"video": {"profile": profile}},
                )
            )
            read_back = manager.get_backend_config(tenant)
            return tenant, read_back.default_profiles

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = dict(
                pool.map(
                    lambda item: write_and_read(*item),
                    (
                        ("alpha:alpha", "video_alpha"),
                        ("beta:beta", "video_beta"),
                    ),
                )
            )

        assert results == {
            "alpha:alpha": {"video": {"profile": "video_alpha"}},
            "beta:beta": {"video": {"profile": "video_beta"}},
        }


def test_llm_fields_resolve_from_primary():
    primary = LLMEndpointConfig(
        model="openai/gemma3:4b",
        api_base="http://cogniverse-vllm-llm-student:8000/v1",
        api_key="placeholder-no-auth-needed",
    )
    cu = _utils(SystemConfig(llm_model="bare:model", base_url=""))
    with patch.object(
        cu, "get_llm_config", return_value=LLMConfig(primary=primary, teacher=primary)
    ):
        assert cu.get("llm_model") == "openai/gemma3:4b"
        assert cu.get("llm_base_url") == "http://cogniverse-vllm-llm-student:8000/v1"
        assert cu.get("llm_api_key") == "placeholder-no-auth-needed"


def test_llm_base_url_falls_back_to_system_config_when_primary_missing():
    cu = _utils(SystemConfig(base_url="http://fallback:8000/v1"))
    # No config.json llm_config → get_llm_config raises → fall back.
    with patch.object(cu, "get_llm_config", side_effect=ValueError("missing")):
        assert cu.get("llm_base_url") == "http://fallback:8000/v1"


def test_empty_primary_api_base_falls_back():
    primary = LLMEndpointConfig(model="openai/gemma3:4b", api_base="")
    cu = _utils(SystemConfig(base_url="http://fallback:8000/v1"))
    with patch.object(
        cu, "get_llm_config", return_value=LLMConfig(primary=primary, teacher=primary)
    ):
        # Empty primary api_base must not shadow a usable system base_url.
        assert cu.get("llm_base_url") == "http://fallback:8000/v1"


class TestScopedConfigCache:
    """ConfigManager must serve per-tenant scoped configs from memory — the
    ensure cascade previously paid one store round-trip (a document visit
    against Vespa) per config group per request."""

    def _manager(self, refresh_s: float = 5.0, max_staleness_s: float = 60.0):
        from cogniverse_foundation.config.manager import ConfigManager
        from cogniverse_foundation.config.unified_config import BackendConfig

        store = MagicMock()
        entry = MagicMock()
        entry.config_value = BackendConfig(
            tenant_id="acme:acme",
            profiles={},
        ).to_dict()
        store.get_config.return_value = entry
        return (
            ConfigManager(
                store=store,
                scoped_config_refresh_s=refresh_s,
                scoped_config_max_staleness_s=max_staleness_s,
            ),
            store,
        )

    def test_repeat_reads_hit_the_store_once(self):
        manager, store = self._manager()
        for _ in range(4):
            manager.get_backend_config(tenant_id="acme:acme")
        assert store.get_config.call_count == 1

    def test_setter_invalidates_immediately(self):
        from cogniverse_foundation.config.unified_config import BackendConfig

        manager, store = self._manager()
        manager.get_backend_config(tenant_id="acme:acme")
        manager.set_backend_config(
            BackendConfig(tenant_id="acme:acme"), tenant_id="acme:acme"
        )
        manager.get_backend_config(tenant_id="acme:acme")
        assert store.get_config.call_count == 2

    def test_zero_max_staleness_reconsults_the_store(self):
        manager, store = self._manager(refresh_s=0.0, max_staleness_s=0.0)
        manager.get_backend_config(tenant_id="acme:acme")
        manager.get_backend_config(tenant_id="acme:acme")
        assert store.get_config.call_count == 2

    def test_returned_config_mutation_does_not_leak_into_cache(self):
        from cogniverse_foundation.config.unified_config import (
            BackendProfileConfig,
        )

        manager, store = self._manager()
        first = manager.get_backend_config(tenant_id="acme:acme")
        first.profiles["injected"] = BackendProfileConfig.from_dict(
            "injected", {"embedding_model": "x", "schema_name": "s"}
        )
        second = manager.get_backend_config(tenant_id="acme:acme")
        assert "injected" not in second.profiles

    def test_absent_config_is_cached_as_default(self):
        from cogniverse_foundation.config.manager import ConfigManager

        store = MagicMock()
        store.get_config.return_value = None
        manager = ConfigManager(store=store)
        for _ in range(3):
            cfg = manager.get_routing_config(tenant_id="acme:acme")
            assert cfg.tenant_id == "acme:acme"
        assert store.get_config.call_count == 1


class TestAKeyReadsOnlyItsOwnConfig:
    """Each stored config is a store read on a serving path, so a key costs the
    reads of the config that holds it and of no other."""

    @pytest.mark.parametrize(
        "key, value, reads",
        [
            ("backend_port", 41077, [("_system", "system_config")]),
            (
                "backend",
                None,
                [("__system__", "backend_config"), ("acme:acme", "backend_config")],
            ),
            ("routing_mode", "tiered", [("acme:acme", "routing_config")]),
            ("telemetry_enabled", True, [("acme:acme", "telemetry_config")]),
            ("no_such_key", "fallback", []),
        ],
    )
    def test_the_stored_configs_a_key_reads(self, key, value, reads):
        from cogniverse_foundation.config.manager import ConfigManager

        store = InMemoryConfigStore()
        store.initialize()
        ConfigManager(store=store).set_system_config(SystemConfig(backend_port=41077))
        asked = []
        stored = store.get_config

        def recording(tenant_id, scope, service, config_key, version=None):
            asked.append((tenant_id, config_key))
            return stored(tenant_id, scope, service, config_key, version)

        store.get_config = recording
        utils = ConfigUtils("acme:acme", config_manager=ConfigManager(store=store))

        got = utils.get(key, "fallback")

        assert sorted(asked) == reads
        if key == "backend":
            assert got == utils._backend_config.to_dict()
        else:
            assert got == value


class TestAnInstanceKeepsTheSystemConfigItHeld:
    def test_a_held_system_config_outlives_a_change(self):
        from cogniverse_foundation.config.manager import ConfigManager

        store = InMemoryConfigStore()
        store.initialize()
        manager = ConfigManager(store=store)
        manager.set_system_config(
            SystemConfig(inference_service_urls={"vllm_colpali": "http://first"})
        )
        held = get_config("acme:acme", manager, hold_system_config=True)
        unread = get_config("acme:acme", manager)

        manager.set_system_config(
            SystemConfig(inference_service_urls={"vllm_colpali": "http://second"})
        )

        assert held.inference_service_urls == {"vllm_colpali": "http://first"}
        assert unread.inference_service_urls == {"vllm_colpali": "http://second"}


class TestJsonConfigCache:
    """config.json is parsed once per (path, mtime) and shared across
    ConfigUtils instances — get_config builds a fresh instance per call."""

    def test_second_instance_reuses_parsed_json(self, tmp_path, monkeypatch):
        import json as json_mod

        from cogniverse_foundation.config import utils as utils_mod

        cfg_file = tmp_path / "config.json"
        cfg_file.write_text('{"backend": {"port": 8080}, "marker": 1}')
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(cfg_file))
        utils_mod._JSON_CONFIG_CACHE.clear()

        loads = []
        real_load = json_mod.load

        def counting_load(fh):
            loads.append(fh.name)
            return real_load(fh)

        monkeypatch.setattr(utils_mod.json, "load", counting_load)

        a = ConfigUtils("acme:acme", config_manager=MagicMock())
        a._load_json_config()
        b = ConfigUtils("acme:acme", config_manager=MagicMock())
        b._load_json_config()

        assert loads == [str(cfg_file)], "file must be parsed exactly once"
        assert a._json_config == b._json_config
        # Instances get isolated copies — mutating one can't corrupt the other.
        a._json_config["marker"] = 999
        assert b._json_config["marker"] == 1

        # Editing the file (new mtime) must invalidate.
        import os as os_mod

        cfg_file.write_text('{"backend": {"port": 9090}, "marker": 2}')
        os_mod.utime(cfg_file, (1e9, 2e9))
        c = ConfigUtils("acme:acme", config_manager=MagicMock())
        c._load_json_config()
        assert c._json_config["marker"] == 2

        utils_mod._JSON_CONFIG_CACHE.clear()

    def test_concurrent_first_read_parses_once(self, tmp_path, monkeypatch):
        from cogniverse_foundation.config import utils as utils_mod

        cfg_file = tmp_path / "config.json"
        expected = {"backend": {"port": 8080}, "marker": "shared"}
        cfg_file.write_text(json.dumps(expected))
        utils_mod._JSON_CONFIG_CACHE.clear()

        worker_count = 12
        ready = threading.Barrier(worker_count)
        load_count = 0
        count_lock = threading.Lock()
        real_load = json.load

        def discover():
            ready.wait()
            return cfg_file

        def counting_load(fh):
            nonlocal load_count
            with count_lock:
                load_count += 1
            time.sleep(0.03)
            return real_load(fh)

        monkeypatch.setattr(
            ConfigUtils, "_discover_config_file", staticmethod(discover)
        )
        monkeypatch.setattr(utils_mod.json, "load", counting_load)

        def load_one():
            config = ConfigUtils("acme", config_manager=MagicMock())
            config._load_json_config()
            return config._json_config

        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            loaded = list(pool.map(lambda _: load_one(), range(worker_count)))

        assert loaded == [expected] * worker_count
        assert load_count == 1

    def test_invalid_json_propagates_with_file_context(self, tmp_path, monkeypatch):
        from cogniverse_foundation.config import utils as utils_mod

        cfg_file = tmp_path / "config.json"
        cfg_file.write_text('{"backend": ')
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(cfg_file))
        utils_mod._JSON_CONFIG_CACHE.clear()
        config = ConfigUtils("acme", config_manager=MagicMock())

        with pytest.raises(json.JSONDecodeError) as exc:
            config._load_json_config()

        assert str(cfg_file) in str(exc.value)
        assert config._json_config is None
        assert utils_mod._JSON_CONFIG_CACHE == {}

    def test_discovered_file_disappearance_propagates(self, tmp_path, monkeypatch):
        from cogniverse_foundation.config import utils as utils_mod

        missing = tmp_path / "removed-config.json"
        monkeypatch.setattr(
            ConfigUtils,
            "_discover_config_file",
            staticmethod(lambda: missing),
        )
        utils_mod._JSON_CONFIG_CACHE.clear()
        config = ConfigUtils("acme", config_manager=MagicMock())

        with pytest.raises(FileNotFoundError, match="removed-config.json"):
            config._load_json_config()

        assert config._json_config is None
        assert utils_mod._JSON_CONFIG_CACHE == {}


class TestResolveDefaultProfile:
    """One key order for every surface that picks a tenant's default profile.

    Upload read ``backend.default_profiles.video.profile`` first; search and
    the dispatcher read only ``active_video_profile``. A tenant that set the
    first while the second still named another profile ingested into one
    corpus and queried another, and an empty result from an un-ingested
    profile is indistinguishable from a corpus with no match.
    """

    def test_default_profiles_wins_over_a_disagreeing_active_profile(self):
        from cogniverse_foundation.config.utils import resolve_default_profile

        config = {
            "backend": {"default_profiles": {"video": {"profile": "video_alpha"}}},
            "active_video_profile": "video_beta",
        }
        assert resolve_default_profile(config) == "video_alpha"

    def test_active_profile_is_the_fallback(self):
        from cogniverse_foundation.config.utils import resolve_default_profile

        config = {"backend": {"profiles": {}}, "active_video_profile": "video_beta"}
        assert resolve_default_profile(config) == "video_beta"

    def test_no_selection_resolves_to_none(self):
        from cogniverse_foundation.config.utils import resolve_default_profile

        assert resolve_default_profile({"backend": {}}) is None
        assert (
            resolve_default_profile(
                {"backend": {"default_profiles": {"video": {"profile": "  "}}}}
            )
            is None
        )

    def test_unusable_shapes_do_not_raise(self):
        from cogniverse_foundation.config.utils import resolve_default_profile

        assert resolve_default_profile({"backend": "not-a-mapping"}) is None
        assert (
            resolve_default_profile(
                {"backend": {"default_profiles": "not-a-mapping"}},
            )
            is None
        )
        assert (
            resolve_default_profile({"backend": {"default_profiles": {"video": 7}}})
            is None
        )

    def test_modality_selects_both_keys(self):
        from cogniverse_foundation.config.utils import resolve_default_profile

        config = {
            "backend": {"default_profiles": {"video": {"profile": "video_alpha"}}},
            "active_image_profile": "image_beta",
        }
        assert resolve_default_profile(config, "image") == "image_beta"


class TestResolveDefaultProfiles:
    """A type's default profile, then the profiles indexed and searched
    beside it."""

    def test_the_default_comes_first_then_each_profile_beside_it(self):
        from cogniverse_foundation.config.utils import resolve_default_profiles

        config = {
            "backend": {
                "default_profiles": {
                    "document": {
                        "profile": "document_embeddinggemma2_sv",
                        "beside": ["document_text_semantic", "document_text_pplx"],
                    },
                    "video": {"profile": "video_alpha"},
                }
            }
        }

        assert [
            resolve_default_profiles(config, modality)
            for modality in ("document", "video", "audio")
        ] == [
            [
                "document_embeddinggemma2_sv",
                "document_text_semantic",
                "document_text_pplx",
            ],
            ["video_alpha"],
            [],
        ]

    def test_the_active_profile_key_is_the_default_when_no_selection_names_one(self):
        from cogniverse_foundation.config.utils import resolve_default_profiles

        assert resolve_default_profiles(
            {"active_image_profile": "image_beta"}, "image"
        ) == ["image_beta"]

    @pytest.mark.parametrize(
        ("selection", "message"),
        [
            (
                {"profile": "pages", "beside": "document_text_semantic"},
                "backend.default_profiles.document.beside must be a list of "
                "profile names, got 'document_text_semantic'",
            ),
            (
                {"profile": "pages", "beside": ["text", ""]},
                "backend.default_profiles.document.beside must be a list of "
                "profile names, got ['text', '']",
            ),
            (
                {"profile": "pages", "beside": ["text", "pages"]},
                "backend.default_profiles.document.beside repeats a profile: "
                "['pages', 'text', 'pages']",
            ),
            (
                {"beside": ["text"]},
                "backend.default_profiles.document.beside names ['text'] but "
                "no default profile is set for them to sit beside",
            ),
        ],
    )
    def test_a_malformed_beside_list_is_refused_naming_it(self, selection, message):
        from cogniverse_foundation.config.utils import resolve_default_profiles

        with pytest.raises(ValueError) as refused:
            resolve_default_profiles(
                {"backend": {"default_profiles": {"document": selection}}},
                "document",
            )

        assert str(refused.value) == message


class TestSelectTypeProfile:
    PROFILES = {
        "audio_clap_semantic": {"type": "audio"},
        "audio_embeddinggemma2": {"type": "audio"},
        "video_embeddinggemma2_sv_chunk_30s": {"type": "video"},
    }

    def test_the_only_profile_of_a_type_is_selected(self):
        from cogniverse_foundation.config.utils import select_type_profile

        assert (
            select_type_profile({"audio_clap_semantic": {"type": "audio"}}, {}, "audio")
            == "audio_clap_semantic"
        )

    def test_the_configured_default_breaks_a_tie(self):
        from cogniverse_foundation.config.utils import select_type_profile

        assert (
            select_type_profile(
                self.PROFILES,
                {"audio": {"profile": "audio_embeddinggemma2"}},
                "audio",
            )
            == "audio_embeddinggemma2"
        )

    def test_a_tie_without_a_default_is_refused_naming_the_candidates(self):
        from cogniverse_foundation.config.utils import select_type_profile

        with pytest.raises(ValueError) as caught:
            select_type_profile(self.PROFILES, {}, "audio")

        assert str(caught.value) == (
            "Multiple profiles available for type 'audio' but no default "
            "configured. Available profiles: ['audio_clap_semantic', "
            "'audio_embeddinggemma2']. Either specify 'profile' in query_dict or "
            "configure backend.default_profiles.audio.profile"
        )

    def test_a_default_of_another_type_is_refused(self):
        from cogniverse_foundation.config.utils import select_type_profile

        with pytest.raises(ValueError) as caught:
            select_type_profile(
                self.PROFILES,
                {"audio": {"profile": "video_embeddinggemma2_sv_chunk_30s"}},
                "audio",
            )

        assert str(caught.value) == (
            "Default profile 'video_embeddinggemma2_sv_chunk_30s' for type 'audio' not "
            "found in available profiles: ['audio_clap_semantic', "
            "'audio_embeddinggemma2']"
        )

    def test_a_type_with_no_profile_is_refused(self):
        from cogniverse_foundation.config.utils import select_type_profile

        with pytest.raises(ValueError) as caught:
            select_type_profile(self.PROFILES, {}, "image")

        assert str(caught.value) == (
            "No profiles found for type 'image'. Available types: ['audio', 'video']"
        )


class TestRankProfileFor:
    """One rule picks the rank profile of every search: the requested one,
    else the profile's default_ranking, else the only one there is."""

    RANKINGS = ["default", "bm25_only", "float_float"]

    def test_the_requested_ranking_wins_over_the_default(self):
        from cogniverse_foundation.config.utils import rank_profile_for

        assert (
            rank_profile_for(
                "notes", {"default_ranking": "float_float"}, self.RANKINGS, "bm25_only"
            )
            == "bm25_only"
        )

    def test_no_request_takes_the_profile_default(self):
        from cogniverse_foundation.config.utils import rank_profile_for

        assert (
            rank_profile_for("notes", {"default_ranking": "float_float"}, self.RANKINGS)
            == "float_float"
        )

    def test_a_schema_with_one_ranking_needs_no_default(self):
        from cogniverse_foundation.config.utils import rank_profile_for

        assert rank_profile_for("notes", {}, {"only": {}}) == "only"

    def test_an_unknown_requested_ranking_is_refused(self):
        from cogniverse_foundation.config.utils import (
            RankingUnavailableError,
            rank_profile_for,
        )

        with pytest.raises(RankingUnavailableError) as caught:
            rank_profile_for(
                "notes", {"default_ranking": "float_float"}, self.RANKINGS, "phased"
            )

        assert str(caught.value) == (
            "Requested strategy 'phased' not found in profile 'notes'. "
            "Available strategies: ['default', 'bm25_only', 'float_float']"
        )

    def test_a_default_the_schema_lacks_is_refused(self):
        from cogniverse_foundation.config.utils import (
            RankingUnavailableError,
            rank_profile_for,
        )

        with pytest.raises(RankingUnavailableError) as caught:
            rank_profile_for("notes", {"default_ranking": "phased"}, self.RANKINGS)

        assert str(caught.value) == (
            "default_ranking 'phased' of profile 'notes' is not one of its "
            "strategies. Available strategies: ['default', 'bm25_only', 'float_float']"
        )

    def test_several_rankings_and_no_default_is_refused_not_guessed(self):
        from cogniverse_foundation.config.utils import (
            RankingUnavailableError,
            rank_profile_for,
        )

        with pytest.raises(RankingUnavailableError) as caught:
            rank_profile_for("notes", {}, self.RANKINGS)

        assert str(caught.value) == (
            "Profile 'notes' declares no default_ranking; name a strategy. "
            "Available strategies: ['default', 'bm25_only', 'float_float']"
        )

    def test_the_refusal_is_a_value_error(self):
        from cogniverse_foundation.config.utils import RankingUnavailableError

        assert RankingUnavailableError.__mro__[1] is ValueError
