"""Exercise the actual shadow compilers separately from the independent scoring code."""

import json
import sys
from contextlib import redirect_stdout

import check_candidate_import as check
import yaml


def control(mid):
    with redirect_stdout(sys.stderr):
        candidate, spec = check.verify_checkpoint(mid)
    # Use the same replay mode so existing holds cannot mask unsupported mechanisms.
    decoder = next(c for c in candidate["components"] if c["role"] == "decoder")
    decoder["operations"][0]["mechanism"] = "unsupported_probe"
    check.common.VALIDATOR.validate(candidate)
    compiler = check.common.compile_candidate if mid == check.llama.MID else check.adapters.compile_replay
    try:
        compiler(yaml.safe_dump(candidate))
    except ValueError as exc:
        if str(exc) != "Unsupported mechanism in components":
            raise
        return dict(
            revision=spec["models"][0]["revision"], status=candidate["review"]["status"], unsupported="rejected"
        )
    raise ValueError(f"Unsupported mechanism accepted by {mid}")


def main():
    ids = sorted([*check.adapters.ROUTES, check.llama.MID])
    check.adapters.release_policy.check_replay_membership(ids)
    results = {mid: control(mid) for mid in ids}
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
