import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reader"))
import release_policy
from catalog import stack
from validation import ArchitectureError, validate_linear_attention


def test_reviewed_graphs_are_revision_bound():
    for entry in release_policy.snapshots().values():
        assert release_policy.approved(entry)
        assert not release_policy.approved(dict(entry, revision="0" * 40))
        assert not release_policy.approved(dict(entry, graph={}))
        assert [row[0] for row in entry["graph"]["compiled"]["layers"]] == stack(entry["architecture"])["layer_types"]


def test_sparse_linear_cache_rejects_missing_index_or_history():
    entry = next(e for e in release_policy.snapshots().values() if e["architecture"]["model_type"] == "qwen4_moe")
    p = stack(entry["architecture"])
    cache = entry["reader"]["cache"]
    validate_linear_attention(p, cache)
    for field in ["fixed", "grow"]:
        with pytest.raises(ArchitectureError, match="Sparse cache"):
            validate_linear_attention(p, {**cache, field: cache[field] - 1})
