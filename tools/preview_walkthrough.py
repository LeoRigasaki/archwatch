"""One offline end-to-end run: signed /add -> durable job -> worker -> real preview -> /status -> owner approval
-> revision-bound PR proposal (Phase 6E.3).

Discord and GitHub Actions are mocks: the interaction is signed with a key generated here, and the mocked Actions
dispatch runs ``run-job`` in-process, as the inactive workflow would. Everything real in between runs unmodified:
intake verification and authorization, the job store, leases, the evidence ledger and packet builder, the
generator, lineage verification, the isolated preview build and the approval checks. Output lands under
build/jobs/ and build/previews/; nothing is published and no model is called.

Usage: python tools/preview_walkthrough.py [--selector ORG/NAME] [--store PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "reader", ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

APP, OWNER, GUILD, CHANNEL = "100000000000000001", "200000000000000002", "300000000000000003", "400000000000000004"


def run(selector, store_path, builder=None, approve_as=OWNER, log=print, approve=True):
    import discord_intake as di
    import preview_approval
    import preview_jobs as pj
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    cfg = di.load_config()
    cfg.update(application_id=APP, allowed_users=[OWNER], allowed_guilds=[GUILD], allowed_channels=[CHANNEL])
    jobs_cfg = pj.load_config()
    store = pj.SQLiteJobStore(store_path)
    intake = di.Intake(cfg, public_key=public, jobs=store, jobs_config=jobs_cfg)

    def interaction(iid, data):
        payload = dict(id=iid, application_id=APP, type=2, version=1, token="walkthrough-token", guild_id=GUILD,
                       channel_id=CHANNEL, member={"user": {"id": OWNER}}, data=data)  # fmt: skip
        body, ts = json.dumps(payload).encode(), str(int(time.time()))
        status, reply = intake.handle(
            {"X-Signature-Timestamp": ts, "X-Signature-Ed25519": key.sign(ts.encode() + body).hex()}, body
        )
        return status, reply["data"]["content"]

    iid = str(int(time.time() * 1000))
    summary = {}
    status, text = interaction(
        iid, dict(id="1", name="add", type=1, options=[dict(name="model", type=3, value=selector)])
    )
    log(f"/add -> HTTP {status}: {text}")
    job_id = pj.job_id_for(di.request_id(APP, iid))
    summary["job_id"] = job_id

    queued_runs = []

    def actions(method, url, headers, body):  # mocked GitHub: accepts the dispatch and queues the workflow run
        if method == "POST":
            inputs = json.loads(body)["inputs"]
            assert set(inputs) == {"job_id", "attempt"}  # only opaque identifiers reach Actions
            queued_runs.append(inputs)
            return 200, {"workflow_run_id": 424242, "html_url": "https://github.example/runs/424242"}
        return 200, {"workflow_runs": [], "status": "completed", "conclusion": "success"}

    started = time.monotonic()
    adapter = pj.ActionsAdapter(cfg, actions, env={})
    while pj.dispatch_once(store, adapter, "walkthrough-worker", jobs_cfg):
        pass
    log(f"worker dispatched: {store.get(job_id)['state']}")
    for inputs in queued_runs:  # the workflow run, as the inactive template would execute run-job
        state = pj.execute_job(store, inputs["job_id"], int(inputs["attempt"]), cfg, builder=builder)
        log(f"mocked Actions run: job {inputs['job_id']} attempt {inputs['attempt']} -> {state}")
    pj.reconcile(store, adapter, jobs_cfg)
    summary["worker_seconds"] = round(time.monotonic() - started, 1)
    job = store.get(job_id)
    summary["state"], summary["reason"] = job["state"], job["reason"]
    summary["result"] = json.loads(job["result_json"]) if job["result_json"] else None
    status_data = dict(id="2", name="status", type=1, options=[dict(name="job", type=3, value=job_id)])
    log(f"/status -> {interaction(iid + '1', status_data)[1]}")
    if job["state"] != "complete" or not (summary["result"] or {}).get("preview") or not approve:
        return summary
    r = summary["result"]
    for label in ("first", "repeat"):
        approval, created = preview_approval.approve(store, job_id, approve_as, revision=r["revision"],
                                                     output_sha=r["output_sha256"][:12],
                                                     preview_sha=r["preview_sha256"][:12], intake_config=cfg)  # fmt: skip
        log(f"owner approval ({label}): new={created} proposal={approval['proposal']}")
    summary["approval"] = approval
    log(f"/status -> {interaction(iid + '2', status_data)[1]}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selector", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--store", type=Path, default=ROOT / "build/jobs/walkthrough.sqlite")
    args = parser.parse_args(argv)
    summary = run(args.selector, args.store)
    out = ROOT / "build/jobs" / summary["job_id"] / "walkthrough.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(f"summary: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
