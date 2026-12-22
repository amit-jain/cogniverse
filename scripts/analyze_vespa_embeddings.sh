#!/bin/bash

# Export one document type from Vespa and check its embeddings.
# Usage: ./analyze_vespa_embeddings.sh <document_type> [num_slices]
#   document_type: the deployed (tenant-scoped) schema, e.g.
#                  video_embeddinggemma2_sv_chunk_30s_acme_production
# Exits with scripts/check_embedding_integrity.py's status.

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <document_type> [num_slices]" >&2
    exit 2
fi

DOCUMENT_TYPE="$1"
NUM_SLICES=${2:-100}
OUTPUT_DIR="outputs/exports/vespa_slices"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "🚀 Vespa Embedding Analysis"
echo "================================"
echo "Document type: $DOCUMENT_TYPE"
echo "Number of slices: $NUM_SLICES"
echo "Output directory: $OUTPUT_DIR"
echo ""

mkdir -p "$OUTPUT_DIR"
rm -f "$OUTPUT_DIR"/slice_*.jsonl

echo "📥 Exporting data from Vespa in $NUM_SLICES slices..."
for slice_id in $(seq 0 $((NUM_SLICES - 1))); do
    printf "  Slice %3d/%d: " "$slice_id" "$((NUM_SLICES - 1))"

    if vespa visit -t local --slices "$NUM_SLICES" --slice-id "$slice_id" --selection "$DOCUMENT_TYPE" > "$OUTPUT_DIR/slice_${slice_id}.jsonl"; then
        lines=$(wc -l < "$OUTPUT_DIR/slice_${slice_id}.jsonl")
        printf "✅ %4d documents\n" "$lines"
    else
        echo "❌ Failed"
        exit 1
    fi

    sleep 0.2
done

echo ""
echo "🔗 Combining all slices..."
cat "$OUTPUT_DIR"/slice_*.jsonl > "$OUTPUT_DIR/all_documents.jsonl"

total_lines=$(wc -l < "$OUTPUT_DIR/all_documents.jsonl")
echo "✅ Export complete: $total_lines total documents"

echo ""
echo "🧪 Checking embedding integrity..."
echo "================================"
uv run python "$SCRIPT_DIR/check_embedding_integrity.py" "$OUTPUT_DIR/all_documents.jsonl"
