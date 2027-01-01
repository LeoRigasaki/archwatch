"""Shared evidence status errors.

``MissingEvidence`` means pinned evidence is simply absent from this machine (not fetched, not provided). It is
deliberately distinct from changed, stale or mismatched evidence, which stays a ``ValueError`` and always fails.
Tests marked ``evidence`` report missing evidence as a skip with its reason, unless ARCHWATCH_REQUIRE_EVIDENCE=1.
"""


class MissingEvidence(FileNotFoundError):
    pass
