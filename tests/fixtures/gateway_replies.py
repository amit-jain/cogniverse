"""A gateway reply for a video search, with and without the tenant's wiki block.

The hits are in the public shape the runtime serves (``_format_public_result``):
a source's own fields under ``metadata``. Every reply renderer (the harness
answer text, Telegram, the web client) is pinned against this one reply.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

VIDEO_HITS = [
    {
        "id": "57985f49_seg_3",
        "document_id": "id:content:video_colpali_smol500_mv_frame_acme_platform"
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
        "document_id": "id:content:video_colpali_smol500_mv_frame_acme_platform"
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
        "profile": "video_colpali_smol500_mv_frame",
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
