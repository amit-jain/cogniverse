from unittest.mock import patch

import pytest

from tests.e2e import inference


@pytest.mark.unit
class TestE2EDeploymentOverrides:
    """The optimizer e2e drives DSPy BootstrapFewShot, which needs a served
    teacher. An override that disables it beats every values file, so the
    teacher must not be switched off here."""

    def _overrides(self, llm_serving="local"):
        with (
            patch(
                "tests.e2e.deployment.conftest.e2e_llm_serving_mode",
                return_value=llm_serving,
            ),
            patch.object(
                inference, "_e2e_docker_network_gateway_ip", return_value="172.20.0.1"
            ),
            patch.object(inference, "e2e_gateway_metadata", return_value={}),
            patch(
                "cogniverse_cli.sandbox.pod_gateway_endpoint",
                return_value="https://host:28080",
            ),
        ):
            return inference._e2e_deployment_overrides()

    def test_does_not_disable_the_teacher_service(self):
        assert "inference.vllm_llm_teacher.enabled" not in self._overrides()

    def test_teacher_gets_the_same_cold_load_startup_grace(self):
        o = self._overrides()
        assert {k: v for k, v in o.items() if "Probe" in k or "Seconds" in k} == {
            "inference.vllm_omni_embed.startupSeconds": "3000",
            "inference.vllm_asr.startupSeconds": "3000",
            "inference.vllm_llm_student.startupSeconds": "3000",
            "inference.vllm_llm_teacher.startupSeconds": "3000",
        }
        assert sorted(k for k in o if k.startswith("inference.vllm_")) == [
            "inference.vllm_asr.startupSeconds",
            "inference.vllm_llm_student.startupSeconds",
            "inference.vllm_llm_teacher.startupSeconds",
            "inference.vllm_omni_embed.startupSeconds",
        ]

    @pytest.mark.parametrize("llm_serving", ["local", "modal"])
    def test_switches_off_no_inference_service(self, llm_serving):
        """The code retriever serves on the e2e cluster too: a teacher run
        pauses it for room instead (argo.optimization.teacherRun.pauses)."""
        o = self._overrides(llm_serving)
        disabled = {
            k.split(".")[1]
            for k, v in o.items()
            if k.endswith(".enabled") and v == "false" and k.startswith("inference.")
        }
        assert disabled == set()

    @pytest.mark.parametrize("llm_serving", ["local", "modal"])
    def test_enables_face_embed_for_video_ingestion(self, llm_serving):
        assert self._overrides(llm_serving)["inference.face_embed.enabled"] == "true"

    def test_deploys_the_messaging_gateway_its_e2e_file_checks(self):
        assert self._overrides()["messaging.enabled"] == "true"

    def test_readiness_probes_cover_embedding_and_transcription_on_a_gpu(self):
        assert inference._e2e_required_model_probes("rocm") == [
            ("http://127.0.0.1:33903", "google/embeddinggemma-2"),
            ("http://127.0.0.1:33905", "openai/whisper-large-v3-turbo"),
        ]

    def test_readiness_probes_cover_transcription_alone_on_cpu(self):
        urls = [url for url, _ in inference._e2e_required_model_probes("cpu")]
        assert urls == ["http://127.0.0.1:33905"]
