"""A gateway reply for a video search, with and without the tenant's wiki block,
and one for a notes search whose hits merge the code search beside it.

The hits are in the public shape the runtime serves (``_format_public_result``
for a search agent, ``DocumentResult`` for the document agent): a source's own
fields under ``metadata``. Every reply renderer (the harness answer text,
Telegram, the web client) is pinned against these replies.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

VIDEO_HITS = [
    {
        "id": "57985f49_seg_3",
        "document_id": "id:content:video_embeddinggemma2_sv_chunk_30s_acme_platform"
        "::57985f49_seg_3",
        "score": 14.826,
        "metadata": {
            "video_id": "57985f49",
            "video_title": "cluster_networking_talk.mp4",
            "segment_description": "A speaker points at a diagram of pods "
            "joined by a virtual bridge.",
            "audio_transcript": "Every pod gets its own IP address.",
        },
        "temporal_info": {"start_time": 75.4, "end_time": 81.0},
    },
    {
        "id": "2bcd2065_seg_0",
        "document_id": "id:content:video_embeddinggemma2_sv_chunk_30s_acme_platform"
        "::2bcd2065_seg_0",
        "score": 10.388,
        "metadata": {
            "video_id": "2bcd2065",
            "video_title": "cni_plugins_demo.mp4",
            "segment_description": "A terminal lists the Calico pods in the "
            "kube-system namespace.",
        },
        "temporal_info": {"start_time": 0.0, "end_time": 6.5},
    },
]

WIKI_PAGES = [
    {
        "id": "wiki_topic_acme_platform_pod_networking",
        "document_id": "id:content:wiki_pages_acme_platform"
        "::wiki_topic_acme_platform_pod_networking",
        "score": 2.374,
        "metadata": {
            "doc_id": "wiki_topic_acme_platform_pod_networking",
            "tenant_id": "acme:platform",
            "page_type": "topic",
            "title": "Pod networking",
            "content": "Every pod gets its own IP address, and pods reach each "
            "other without NAT.\n\n---\n\nThe CNI plugin wires each pod's "
            "interface to the node bridge.",
            "slug": "pod-networking",
            "query": "how do pods talk to each other",
            "agent_used": "summarizer_agent",
            "entities": '["Pod networking"]',
            "sources": "[]",
            "cross_references": "[]",
            "update_count": 3,
            "created_at": "2026-10-13T00:00:00+00:00",
            "updated_at": "2026-11-02T00:00:00+00:00",
        },
    },
    {
        "id": "wiki_session_acme_platform_cni_choice",
        "document_id": "id:content:wiki_pages_acme_platform"
        "::wiki_session_acme_platform_cni_choice",
        "score": 1.902,
        "metadata": {
            "doc_id": "wiki_session_acme_platform_cni_choice",
            "tenant_id": "acme:platform",
            "page_type": "session",
            "title": "Session — which CNI plugin do we run",
            "content": "We run Calico rather than Flannel because it enforces "
            "network policies.",
            "slug": "which-cni-plugin-do-we-run",
            "query": "which CNI plugin do we run",
            "agent_used": "summarizer_agent",
            "entities": '["Calico", "Flannel"]',
            "sources": "[]",
            "cross_references": "[]",
            "update_count": 1,
            "created_at": "2026-10-20T00:00:00+00:00",
            "updated_at": "2026-10-20T00:00:00+00:00",
        },
    },
]

WIKI_FOUND = {
    "agent": "wiki_search_agent",
    "profile": "wiki_semantic",
    "results": WIKI_PAGES,
    "results_count": 2,
}
WIKI_FOUND_NOTHING = {
    "agent": "wiki_search_agent",
    "profile": "wiki_semantic",
    "results": [],
    "results_count": 0,
}
WIKI_TIMED_OUT = {"degraded": "wiki search timed out after 4 s"}


def gateway_search_reply(wiki: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The dispatcher's gateway reply for a video search: the routed search's
    reply at the top level, that reply again under ``downstream_result``, the
    triage under ``gateway``, and ``wiki`` when one is given."""
    downstream: Dict[str, Any] = {
        "status": "success",
        "agent": "search_agent",
        "message": "Found 2 results for 'how do pods talk to each other'",
        "results_count": 2,
        "results": VIDEO_HITS,
        "profile": "video_embeddinggemma2_sv_chunk_30s",
        "profiles": [],
        "degraded_profiles": [],
        "query_rewrite": {"enhanced_query": None, "degraded": None},
        "search_mode": "single_profile",
        "modality": "video",
        "span_id": "00000000000000ab",
    }
    reply = dict(downstream)
    reply["agent"] = "gateway_agent"
    reply["downstream_result"] = downstream
    reply["gateway"] = {
        "complexity": "simple",
        "modality": "video",
        "generation_type": "raw_results",
        "routed_to": "search_agent",
        "confidence": 0.91,
    }
    if wiki is not None:
        reply["wiki"] = wiki
    return reply


NOTES_QUERY = "what port does the web client's server listen on"
NOTE_HITS = [
    {
        "document_id": "acme_port_notes",
        "document_url": "/acme_platform_notes/acme_port_notes.txt",
        "title": "Web Client Notes",
        "page_number": None,
        "page_count": 1,
        "document_type": "txt",
        "content_preview": "Web Client Notes. The web client's server listens on "
        "port 8090 behind the ingress.",
        "relevance_score": 1.0026,
        "strategy_used": "text",
        "metadata": {},
    },
    {
        "document_id": "acme_heap_notes",
        "document_url": "/acme_platform_notes/acme_heap_notes.txt",
        "title": "Vespa Sizing Notes",
        "page_number": None,
        "page_count": 1,
        "document_type": "txt",
        "content_preview": "Vespa Sizing Notes. The Vespa config server is given "
        "a two gigabyte heap.",
        "relevance_score": 0.9007,
        "strategy_used": "text",
        "metadata": {},
    },
]
CODE_HITS = [
    {
        "id": "code_a1_web_server_serve_web_client_1_w0000",
        "document_id": "id:content:code_lateon_mv_acme_platform"
        "::code_a1_web_server_serve_web_client_1_w0000",
        "score": 8.715,
        "metadata": {
            "chunk_name": "serve_web_client",
            "chunk_type": "function",
            "code_id": "web_server_serve_web_client_1",
            "file_path": "/repo/web_server.py",
            "language": "python",
            "signature": 'def serve_web_client(host="0.0.0.0", port=8090):',
            "source_code": 'def serve_web_client(host="0.0.0.0", port=8090):\n'
            "    return start_server(host, port)",
            "source_id": "web_server_serve_web_client_1",
            "source_title": "serve_web_client",
        },
    },
    {
        "id": "code_a1_vespa_sizing_config_server_jvm_args_1_w0000",
        "document_id": "id:content:code_lateon_mv_acme_platform"
        "::code_a1_vespa_sizing_config_server_jvm_args_1_w0000",
        "score": 6.102,
        "metadata": {
            "chunk_name": "config_server_jvm_args",
            "chunk_type": "function",
            "code_id": "vespa_sizing_config_server_jvm_args_1",
            "file_path": "/repo/vespa_sizing.py",
            "language": "python",
            "signature": "def config_server_jvm_args(heap_mb=2048):",
            "source_code": "def config_server_jvm_args(heap_mb=2048):\n"
            '    return [f"-Xmx{heap_mb}m"]',
            "source_id": "vespa_sizing_config_server_jvm_args_1",
            "source_title": "config_server_jvm_args",
        },
    },
]
NOTES_SPAN = "00000000000000c1"
CODE_SPAN = "00000000000000c2"
CODE_FAILED = (
    "code search failed: EncoderUnavailableError: Query encoder for profile "
    "'code_lateon_mv' is unavailable"
)


def gateway_notes_and_code_reply(code_degraded: Optional[str] = None) -> Dict[str, Any]:
    """The dispatcher's gateway reply for a notes search of a tenant that also
    serves code: the notes reply under ``downstream_result``, the code
    search's reply under ``searched_with``, and the two lists of hits merged
    rank by rank, each tagged with its source and its search's span. With
    ``code_degraded`` the code search did not run: the hits are the notes'
    alone and ``searched_with`` names why."""
    notes: Dict[str, Any] = {
        "status": "success",
        "agent": "document_agent",
        "message": f"Found 2 documents for '{NOTES_QUERY}'",
        "results_count": 2,
        "results": NOTE_HITS,
        "span_id": NOTES_SPAN,
    }
    reply = dict(notes)
    reply["agent"] = "gateway_agent"
    reply["downstream_result"] = notes
    reply["gateway"] = {
        "complexity": "simple",
        "modality": "document",
        "generation_type": "raw_results",
        "routed_to": "document_agent",
        "confidence": 0.95,
    }
    if code_degraded is not None:
        reply["searched_with"] = [{"source": "code", "degraded": code_degraded}]
        return reply
    code = {
        "status": "success",
        "agent": "code_search_agent",
        "message": f"Found 2 results for '{NOTES_QUERY}'",
        "results_count": 2,
        "results": CODE_HITS,
        "profile": "code_lateon_mv",
        "profiles": [],
        "degraded_profiles": [],
        "query_rewrite": {"enhanced_query": None, "degraded": None},
        "search_mode": "single_profile",
        "modality": "code",
        "span_id": CODE_SPAN,
    }
    port, heap = NOTE_HITS
    web, sizing = CODE_HITS
    reply["message"] = f"Found 4 results for '{NOTES_QUERY}'"
    reply["results_count"] = 4
    reply["results"] = [
        {**port, "source": "document", "span_id": NOTES_SPAN},
        {**web, "source": "code", "span_id": CODE_SPAN},
        {**heap, "source": "document", "span_id": NOTES_SPAN},
        {**sizing, "source": "code", "span_id": CODE_SPAN},
    ]
    reply["searched_with"] = [{"source": "code", **code}]
    return reply
