"""Regenerate architecture entries from evidence ledgers under varied conditions and require identical output.

For every case in tests/fixtures/ledgers/cases.yaml whose evidence is present locally: build the packet twice
(two hash seeds, separate processes) and require the same digest; then generate in forward order, reverse order,
in separate processes with different PYTHONHASHSEED values, from concurrent threads, and directly after a failed
generation (a packet with one changed evidence digest, which must be refused). Every run of one case must yield
the same bytes, with a lineage record. Offline; never imports or runs publisher code.

Usage: python tools/regeneration_matrix.py [--out DIR] [--reference NAME=PATH ...] [CASE ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests/fixtures/ledgers/cases.yaml"
sys.path.insert(0, str(ROOT / "tools"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_packet(case, out, seed):
    cmd = [sys.executable, str(ROOT / "tools/packet_builder.py"), str(ROOT / case["ledger"]), str(out)]
    if case.get("draft"):
        cmd += ["--draft", case["draft"]]
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    subprocess.run(cmd, cwd=ROOT, env=env, check=True, capture_output=True)
    return sha(out / "packet.yaml")


GEN = "import sys; sys.path.insert(0, 'tools'); import arch_generate as g; [g.main(p, o) for p, o in zip(sys.argv[1::2], sys.argv[2::2])]"


def generate_process(pairs, seed):
    args = [str(x) for pair in pairs for x in pair]
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    subprocess.run([sys.executable, "-c", GEN, *args], cwd=ROOT, env=env, check=True, capture_output=True)


def run(names, out):
    cases = yaml.safe_load(CASES.read_text())
    import arch_generate
    import packet_builder
    from evidence_status import MissingEvidence

    results, skipped = {}, {}
    packets = {}
    for name in names or sorted(cases):
        case = cases[name]
        try:
            packet_builder.load(ROOT / case["ledger"])
            if case.get("draft") and not (ROOT / case["draft"]).is_file():
                raise MissingEvidence(case["draft"])
        except MissingEvidence as error:
            skipped[name] = str(error)
            continue
        a, b = out / name / "packet-a", out / name / "packet-b"
        digests = {build_packet(case, a, 0), build_packet(case, b, 12345)}
        if len(digests) != 1:
            raise SystemExit(f"{name}: packet builds differ across processes and hash seeds")
        packets[name] = a / "packet.yaml"
        results[name] = dict(packet_sha256=digests.pop(), runs={})
    names = list(packets)

    def record(label, name, path):
        if not arch_generate.lineage_path(path).is_file():
            raise SystemExit(f"{name}/{label}: no lineage record")
        arch_generate.verify_lineage(path, packets[name])
        results[name]["runs"][label] = sha(path)

    for order, seq in (("forward", names), ("reverse", names[::-1])):
        for name in seq:
            path = out / name / f"{order}.yaml"
            arch_generate.main(packets[name], path)
            record(order, name, path)
    for seed in (0, 1, 987654321):
        pairs = [(packets[n], out / n / f"process-{seed}.yaml") for n in names]
        generate_process(pairs, seed)
        for n, (_, path) in zip(names, pairs):
            record(f"process-seed-{seed}", n, path)
    with ThreadPoolExecutor(4) as pool:
        jobs = [(n, out / n / f"thread-{i}.yaml") for i in range(2) for n in names]
        list(pool.map(lambda job: arch_generate.main(packets[job[0]], job[1]), jobs))
    for n, path in jobs:
        record(f"thread-{path.stem}", n, path)
    for name in names:  # a refused generation must not leave state that changes the next one
        broken = out / name / "broken"
        broken.mkdir(exist_ok=True)
        data = yaml.safe_load(packets[name].read_text())
        data["sources"][0]["sha256"] = "0" * 64
        (broken / "packet.yaml").write_text(yaml.safe_dump(data, sort_keys=True))
        try:
            arch_generate.main(broken / "packet.yaml", broken / "out.yaml")
        except ValueError:
            pass
        else:
            raise SystemExit(f"{name}: a packet with changed evidence was not refused")
        path = out / name / "after-failure.yaml"
        arch_generate.main(packets[name], path)
        record("after-failure", name, path)
    for name, r in results.items():
        r["identical"] = len(set(r["runs"].values())) == 1
        r["output_sha256"] = next(iter(r["runs"].values()))
    return results, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", action="append", default=[], help="NAME=PATH of an earlier output")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="regen-") as tmp:
        out = args.out or Path(tmp)
        results, skipped = run(args.cases, out)
        for item in args.reference:
            name, path = item.split("=", 1)
            if name in results:
                results[name]["matches_reference"] = sha(path) == results[name]["output_sha256"]
        print(json.dumps(dict(results={k: {kk: vv for kk, vv in v.items() if kk != "runs"} | {"runs": len(v["runs"])}
                                        for k, v in results.items()}, skipped=skipped), indent=1, sort_keys=True))  # fmt: skip
    if not all(r["identical"] for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
