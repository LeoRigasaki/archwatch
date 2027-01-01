"""Phases 6D.1-6D.4: from an owner request to an exact, reproducible account of what stops a checkpoint.

  resolve <name or org/repo[@sha]> [...]   online: official repository, pinned revision, or a clarification request
  pin <org/repo@sha>                       online: candidate evidence (6C fixture format) under tests/fixtures/candidates
  collect <org/repo@sha> [--replace]       online: pin every evidence source (tools/claim_sources.py)
  evidence <org/repo@sha> [--claims]       offline: the per-claim evidence ledger
  compose <org/repo@sha> [--yaml]          offline: admission by registry composition (tools/compose.py)
  trace <org/repo@sha>                     offline: the production analysis, admission and rendering paths, stage by stage

Nothing here changes the release. The trace runs the unmodified `pipeline.analyze`, `publication`, `compile_record`
and `specgen.generate` against pinned evidence materialised into a temporary hub cache, with every outbound
connection refused. Downloaded publisher code is read as text by the existing code scanner and never executed.
"""

import argparse
import gzip
import json
import re
import shutil
import socket
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from evidence_status import MissingEvidence

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "reader"), str(ROOT / "tools")]

import reader_candidate as rc  # noqa: E402
import yaml  # noqa: E402

from archwatch import hub, mechanisms, selection, watcher  # noqa: E402

CANDIDATES = ROOT / "tests" / "fixtures" / "candidates"  # owner-requested evidence; never a production pin
FIXTURE_ROOTS = (CANDIDATES, rc.FIXTURES)
SHA = re.compile(r"[0-9a-f]{40}")
REQUEST = re.compile(r"(?P<repo>[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)(?:@(?P<rev>[0-9a-f]{40}))?")


# ---------------------------------------------------------------- resolve an owner request


@dataclass
class Resolution:
    query: str
    status: str  # pinned | ambiguous | not_found | unofficial | excluded | derivative | conflicting | out_of_scope
    #             | catalogued | duplicate
    repo: str | None = None
    revision: str | None = None
    publisher: str | None = None
    reason: str = ""
    choices: list = field(default_factory=list)  # for ambiguous requests: official repositories to choose from
    alternatives: list = field(default_factory=list)  # related official repositories the owner may have meant


def policies():
    return (
        selection.load_policy(ROOT / "config" / "selection.yaml"),
        watcher.load_policy(ROOT / "config" / "watcher.yaml"),
    )


def catalog():
    """Released checkpoints -> their revisions, read from the inputs the release is built from (tools/wave4.py):
    the base catalog, the popular-suite and qualification records, and the hybrid pins. A later input replaces an
    earlier one, as in the build. Membership must equal reader/release.json exactly."""
    from reader_verify import SUITES

    import catalog as reader_catalog
    import hybrid
    from release_policy import approved_records, snapshots

    revisions = {r["id"]: {r["source_commit"]} for r in approved_records()}
    revisions.update({r["id"]: {r["revision"]} for r in snapshots().values()})
    for m in yaml.load(reader_catalog.CATALOG.read_bytes(), Loader=reader_catalog.CatalogLoader)["models"]:
        revisions[m["id"]] = {m["revision"], (m.get("reader") or {}).get("source_commit", m["revision"])}
    records = [ROOT / "reader" / f for f in SUITES["popular"]["records"].values()]
    records += sorted((ROOT / "reader/checks/fixtures/qualification").glob("google*.json"))
    for path in records:
        r = json.loads(path.read_bytes())
        revisions[r["id"]] = {r["source_commit"]}
    for mid, pin in hybrid.PINS.items():
        revisions[mid] = {pin["revision"]}
    members = set(json.loads((ROOT / "reader" / "release.json").read_text())["models"])
    if set(revisions) != members:
        raise ValueError("release inputs and reader/release.json membership disagree")
    return revisions


def excluded():
    return json.loads((ROOT / "reader" / "release.json").read_text()).get("excluded", {})


def by_identity(mapping):
    """Hub repository IDs are case-insensitive: index by casefolded ID, keeping the canonical spelling."""
    out = {}
    for key, value in mapping.items():
        if key.casefold() in out:
            raise ValueError(f"two entries share one repository identity: {key}")
        out[key.casefold()] = (key, value)
    return out


def canonical_id(repo, api):
    """The Hub's own spelling of a repository ID (requests may use any capitalisation)."""
    found = getattr((api or hub.HfApi()).model_info(repo), "id", None)
    return found if isinstance(found, str) and found.casefold() == repo.casefold() else repo


def relations(info):
    """Every derivative relation the metadata declares: base_model_relation and base_model:<kind>:<base> tags."""
    found = set()
    if info.get("base_model_relation"):
        found.add(info["base_model_relation"])
    for tag in info.get("tags") or []:
        parts = tag.split(":", 2)
        if len(parts) == 3 and parts[0] == "base_model":
            found.add(parts[1])
    return found


def normalize(text):
    return re.sub(r"[\s_]+", "-", text.strip().casefold())


def packaging_base(repo, policy):
    """`org/Name-FP8` -> `org/Name` when the suffix is a packaging marker (selection.yaml packaging_suffixes)."""
    org, name = repo.split("/", 1)
    for suffix in policy["packaging_suffixes"]:
        if name.casefold().endswith("-" + suffix.casefold()):
            return f"{org}/{name[: -len(suffix) - 1]}"
    return None


def canonical_org(repo, policy):
    org, name = repo.split("/", 1)
    return f"{policy.get('retired', {}).get(org, org)}/{name}"


def resolve(query, *, api=None, policy=None, wpolicy=None, released=None, exclusions=None, allow_unofficial=False):
    """Turn a model name or Hub ID into one pinned official checkpoint, or say exactly why not."""
    if policy is None or wpolicy is None:
        policy, wpolicy = policies()
    released = catalog() if released is None else released
    exclusions = excluded() if exclusions is None else exclusions
    query = query.strip()
    if not query:
        raise ValueError("empty request")
    m = REQUEST.fullmatch(query)
    if m:
        return pin_request(query, canonical_org(m["repo"], policy), m["rev"], api, policy, wpolicy, released,
                           exclusions, allow_unofficial)  # fmt: skip
    if "/" in query or "@" in query:
        return Resolution(query, "not_found", reason="not a Hub ID: expected org/name or org/name@<40-hex sha>")
    term = normalize(query)
    api = api or hub.HfApi()
    search = query.replace(" ", "-")
    # One search per official namespace (the `hf models ls --author` approach): a popular name cannot push the
    # publisher's own repository out of a single global result page full of third-party copies.
    namespaces = sorted({org for orgs in policy["publishers"].values() for org in orgs}, key=str.casefold)
    with ThreadPoolExecutor(max_workers=8) as pool:
        found = list(
            pool.map(lambda org: [i.id for i in api.list_models(author=org, search=search, limit=100)], namespaces)
        )
    official, unofficial, variants = [], [], []
    for repo in (canonical_org(r, policy) for ids in found for r in ids):
        if selection.publisher_of(repo, policy) is None:
            continue  # an author filter returned another namespace: ignore it
        (variants if packaging_base(repo, policy) else official).append(repo)
    official = sorted(set(official))
    if not official:  # only to explain the refusal: are there third-party copies under that name?
        unofficial = [
            i.id for i in api.list_models(search=search, limit=50) if selection.publisher_of(i.id, policy) is None
        ]
    if (
        len(official) > 1
    ):  # an official namespace can still publish another publisher's derivative (quantization, merge)
        official = [r for r in official if not third_party_derivative(r, api, policy)]
    exact = [r for r in official if normalize(r.split("/", 1)[1]) == term or normalize(r) == term]
    if len(exact) == 1:
        chosen, why = exact[0], "exact official name"
    elif len(exact) > 1:
        return Resolution(query, "ambiguous", reason="several official repositories share this name", choices=exact)
    elif len(official) == 1:
        chosen, why = official[0], "the only official repository matching the name"
    elif official:
        return Resolution(query, "ambiguous", reason="several official repositories match; name one",
                          choices=official)  # fmt: skip
    else:
        reason = "no official repository matches"
        if unofficial:
            reason += f"; only third-party repositories ({len(unofficial)}) such as {sorted(unofficial)[0]}"
        return Resolution(query, "not_found", reason=reason)
    result = pin_request(query, chosen, None, api, policy, wpolicy, released, exclusions, allow_unofficial)
    result.alternatives = [r for r in official if r != chosen] + sorted(set(variants))
    if result.status == "pinned":
        result.reason = why + (f"; {result.reason}" if result.reason else "")
    return result


def pin_request(query, repo, rev, api, policy, wpolicy, released, exclusions, allow_unofficial):
    released, exclusions = by_identity(released), by_identity(exclusions)
    key = repo.casefold()
    if key in exclusions:  # before any Hub lookup, whatever the capitalisation
        repo, entry = exclusions[key]
        return Resolution(query, "excluded", repo, rev, selection.publisher_of(repo, policy),
                          f"excluded by decision: {entry['reason']}")  # fmt: skip
    repo = released[key][0] if key in released else repo
    publisher = selection.publisher_of(repo, policy)
    if publisher is None and not allow_unofficial:
        return Resolution(
            query, "unofficial", repo, rev, None, "namespace is not an official publisher in selection.yaml"
        )
    base = packaging_base(repo, policy)
    if base:
        return Resolution(query, "derivative", repo, rev, publisher, f"packaging variant; request {base} instead")
    if key not in released:
        repo = canonical_id(repo, api)
    # A pinned revision is never substituted: hub.repo_info refuses any other resolved sha.
    info = hub.repo_info(repo, revision=rev, api=api) if rev else hub.repo_info(repo, refresh=True, api=api)
    candidate = {"id": repo, "info": info}
    declared = relations(info) & {"finetune", "adapter", "merge", "quantized"}
    if len(declared) > 1:  # contradictory metadata is held for clarification, never resolved by preference
        return Resolution(query, "conflicting", repo, info["sha"], publisher,
                          "metadata declares several derivative relations: " + ", ".join(sorted(declared)))  # fmt: skip
    relation = selection.derivative(candidate, policy)
    note = ""
    if relation and first_party(info, publisher, relation, policy):
        # The publisher's own post-trained release of its own base (gemma-4-12B-it, DeepSeek-V3.2) is a release in
        # its own right; discovery's derivative rule would skip it, an owner request does not.
        note, relation = f"first-party {relation} of {', '.join(bases(info))}", None
    if relation:
        return Resolution(query, "derivative", repo, info["sha"], publisher, f"{relation} of {info.get('base_model')}")
    scope = selection.scope_exclusion(candidate, wpolicy)
    if scope:
        return Resolution(query, "out_of_scope", repo, info["sha"], publisher, scope)
    if key in released:
        revisions = released[key][1]
        revisions = {revisions} if isinstance(revisions, str) else set(revisions)
        same = info["sha"] in revisions
        reason = "already in the catalog at this revision" if same else f"catalogued at {', '.join(sorted(revisions))}"
        return Resolution(query, "catalogued", repo, info["sha"], publisher, reason)
    return Resolution(query, "pinned", repo, info["sha"], publisher, note)


def bases(info):
    base = info.get("base_model")
    base = [base] if isinstance(base, str) else list(base or [])
    for tag in info.get("tags") or []:
        parts = tag.split(":", 2)
        if len(parts) == 3 and parts[0] == "base_model" and parts[2] not in base:
            base.append(parts[2])
    return base


def first_party(info, publisher, relation, policy):
    """A fine-tune or merge whose every base belongs to the same official publisher."""
    found = bases(info)
    return (
        relation in ("finetune", "merge")
        and relations(info) & {"finetune", "adapter", "merge", "quantized"} == {relation}
        and publisher is not None
        and bool(found)
        and all(selection.publisher_of(b, policy) == publisher for b in found)
    )


def third_party_derivative(repo, api, policy):
    info = hub.repo_info(repo, refresh=True, api=api)
    if len(relations(info) & {"finetune", "adapter", "merge", "quantized"}) > 1:
        return False  # kept as a choice so the conflict is reported, not silently dropped
    relation = selection.derivative({"id": repo, "info": info}, policy)
    return bool(relation) and not first_party(info, selection.publisher_of(repo, policy), relation, policy)


def resolve_many(queries, **kwargs):
    """Resolve several requests; a checkpoint requested twice (same ID and revision) is kept once."""
    seen, out = set(), []
    for q in queries:
        r = resolve(q, **kwargs)
        key = (r.repo.casefold() if r.repo else None, r.revision)
        if r.repo and key in seen:
            r = Resolution(q, "duplicate", r.repo, r.revision, r.publisher, "requested earlier in this batch")
        seen.add(key)
        out.append(r)
    return out


# ---------------------------------------------------------------- pinned evidence


def analysis_files(info):
    """Exactly the repository files `pipeline.analyze` reads (config, card, root modelling code, shard indexes)."""
    files = info["files"]
    wanted = [f for f in ("config.json", "params.json", "README.md", "model.safetensors.index.json") if f in files]
    wanted += sorted(
        f for f in files if "/" not in f and f.endswith(".py") and f.startswith(("modeling_", "configuration_"))
    )
    wanted += hub.per_shard_indexes(info)
    return wanted


def folder_for(mid, rev):
    name = f"{mid.replace('/', '__')}@{rev}"
    for root in FIXTURE_ROOTS:
        if (root / name / "MANIFEST.json").exists():
            return root / name
    raise FileNotFoundError(f"no pinned evidence for {mid}@{rev} (tools/onboard.py pin {mid}@{rev})")


def evidence_folder(mid, rev):
    """Where collected evidence for `mid@rev` goes: its candidate folder. A released checkpoint's approved fixture
    (tests/fixtures/real) is never modified; its files are copied unchanged into a candidate folder first."""
    folder = folder_for(mid, rev)
    if folder.parent == CANDIDATES:
        return folder
    check_manifest(folder)
    target = CANDIDATES / folder.name
    shutil.copytree(folder, target)
    return target


def read_evidence(folder, name):
    """A pinned file, stored or listed in sources.json and verified against its sha256."""
    plain, packed = folder / rc.stored_name(name), folder / (name + ".gz")
    if plain.exists() and not plain.name.endswith(".gz"):
        return plain.read_bytes()
    if packed.exists():
        return gzip.decompress(packed.read_bytes())
    sources = json.loads((folder / "sources.json").read_text()) if (folder / "sources.json").exists() else {}
    if name not in sources:
        raise FileNotFoundError(f"{folder.name}: {name} is neither stored nor listed in sources.json")
    target = rc.DOWNLOADS / folder.name / name
    if not target.exists():
        raise MissingEvidence(f"{folder.name}: {name} must be fetched first (tools/reader_candidate.py fetch-sources)")
    data = target.read_bytes()
    if rc.sha256(data) != sources[name]["sha256"]:
        raise ValueError(f"{folder.name}: {name} does not match its pinned sha256")
    return data


def check_manifest(folder):
    manifest = json.loads((folder / "MANIFEST.json").read_text())
    stored = {p.name: rc.sha256(p.read_bytes()) for p in sorted(folder.iterdir()) if p.name != "MANIFEST.json"}
    if manifest["files"] != stored:
        raise ValueError(f"{folder.name}: fixture files differ from MANIFEST.json")
    return manifest["checkpoint"]


def pin(mid, rev, root=CANDIDATES, *, api=None, **resolver):
    """Online, bounded: write candidate evidence in the 6C fixture format. No weights are downloaded.
    The checkpoint must first pass the resolver: excluded, catalogued, unofficial or derivative IDs are refused."""
    resolution = resolve(f"{mid}@{rev}", api=api, **resolver)
    if resolution.status != "pinned":
        raise ValueError(
            f"{mid}@{rev} is not eligible for evidence collection: {resolution.status} ({resolution.reason})"
        )
    mid = resolution.repo
    info = hub.repo_info(mid, revision=rev, api=api)
    out = root / f"{mid.replace('/', '__')}@{rev}"
    out.mkdir(parents=True, exist_ok=True)
    permissive = (info.get("license") or "").lower() in rc.PERMISSIVE
    sources = {}
    for name in analysis_files(info):
        url = f"https://huggingface.co/{mid}/resolve/{rev}/{name}"
        data = rc.get(url, rc.MAX_INDEX_BYTES if name.endswith(".index.json") else rc.MAX_BYTES)
        if permissive and not name.endswith(".py"):  # modelling code is never stored, whatever the licence
            (out / rc.stored_name(name)).write_bytes(
                gzip.compress(data, 9, mtime=0) if name.endswith(".index.json") else data
            )
        else:
            sources[name] = {"url": url, "sha256": rc.sha256(data), "bytes": len(data)}
            target = rc.DOWNLOADS / out.name / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    if sources:
        (out / "sources.json").write_text(json.dumps(sources, indent=1, sort_keys=True) + "\n")
    tensors = hub.safetensors_headers(mid, info=info)  # bounded range reads of each shard header
    (out / "tensors.json.gz").write_bytes(gzip.compress(rc.inventory_bytes(tensors), 9, mtime=0))
    keep = ("sha", "created_at", "last_modified", "files", "license", "license_name", "pipeline_tag", "tags",
            "base_model", "base_model_relation")  # fmt: skip
    (out / "repo_info.json").write_text(
        json.dumps({k: info[k] for k in keep if k in info}, indent=1, sort_keys=True) + "\n"
    )
    files = {p.name: rc.sha256(p.read_bytes()) for p in sorted(out.iterdir()) if p.name != "MANIFEST.json"}
    (out / "MANIFEST.json").write_text(
        json.dumps({"checkpoint": f"{mid}@{rev}", "files": files}, indent=1, sort_keys=True) + "\n"
    )
    return out


# ---------------------------------------------------------------- offline trace


@contextmanager
def offline():
    """Refuse every outbound connection while pinned evidence is analysed."""
    connect, lookup = socket.socket.connect, socket.getaddrinfo

    def refuse(self, address, *args, **kwargs):
        raise OSError(f"offline trace: refused connection to {address!r}")

    def refuse_lookup(host, *args, **kwargs):
        raise OSError(f"offline trace: refused name lookup for {host!r}")

    socket.socket.connect, socket.getaddrinfo = refuse, refuse_lookup
    try:
        yield
    finally:
        socket.socket.connect, socket.getaddrinfo = connect, lookup


@contextmanager
def pinned_hub(mid, rev, folder):
    """A temporary hub cache holding exactly the pinned evidence. Files absent from the pinned file list do not
    exist at that revision, which is what the Hub would answer; anything else must come from the cache."""
    checkpoint = check_manifest(folder)
    if checkpoint != f"{mid}@{rev}":
        raise ValueError(f"{folder.name} pins {checkpoint}, not {mid}@{rev}")
    info = json.loads((folder / "repo_info.json").read_text())
    if info.get("sha") != rev:
        raise ValueError(f"{folder.name}: repo_info is for {info.get('sha')}, not {rev}")
    tmp = Path(tempfile.mkdtemp(prefix="archwatch-onboard-"))
    directory = tmp / mid.replace("/", "__") / rev
    directory.mkdir(parents=True)
    for name in analysis_files(info):
        (directory / name.replace("/", "__")).write_bytes(read_evidence(folder, name))
    tensors = json.loads(gzip.decompress((folder / "tensors.json.gz").read_bytes()))
    (directory / "_tensors.json").write_text(json.dumps(tensors))
    saved_cache, saved_text = hub.CACHE, hub.get_text

    def get_text(repo, path, *, revision=None):
        if repo == mid and path not in info["files"]:
            return None
        return saved_text(repo, path, revision=revision)

    hub.CACHE, hub.get_text = tmp, get_text
    try:
        (directory / "_shards.json").write_text(json.dumps(hub.weight_shards(mid, info)))
        yield info
    finally:
        hub.CACHE, hub.get_text = saved_cache, saved_text
        shutil.rmtree(tmp, ignore_errors=True)


def registry_stage(record, analysis):
    """The shared mechanism registry's view, with implementation capability and model evidence kept apart.

    status   unsupported          an operation has no reviewed composer, or a layer kind is unregistered
             conflicting          sources disagree on a fact the mechanism requires
             evidence_incomplete  a required fact is missing
             unchecked            every required fact is present, at least one from a single source
             verified             capability supported and every required fact verified by two sources

    Capability is decided first because it blocks regardless of evidence; the evidence verdict is always reported.
    """
    facts = {k: v["value"] for k, v in record["facts"].items()}
    checks = {c["field"]: c["status"] for c in record["checks"]}
    view = mechanisms.assess(analysis["layer_kinds"], facts, checks)
    evidence = view["evidence"]
    if view["capability"] != "supported":
        status = "unsupported"
    else:
        status = {"incomplete": "evidence_incomplete"}.get(evidence, evidence)
    return stage(
        status,
        error=registry_message(view) if status in ("unsupported", "conflicting", "evidence_incomplete") else None,
        **view,
        retained_verified_facts=analysis["verified_fields"],
        retained_unchecked_facts=analysis["unchecked_claims"],
    )


def claims_stage(mid, rev, folder, record):
    """The per-claim evidence ledger from collected sources (tools/onboard.py collect); offline."""
    import claim_sources as collect_evidence

    if not (folder / collect_evidence.INDEX).exists():
        return stage("not_collected", error=None, next=f"tools/onboard.py collect {mid}@{rev}"), None
    ledger, err = attempt(lambda: collect_evidence.build_ledger(mid, rev, folder, record))
    if ledger is None:
        return stage("blocked", error=err), None
    issues = ledger["tensor_issues"]
    conflicts = sorted(f for f, c in ledger["claims"].items() if c["status"] == "conflicting")
    parts = [f"conflicting evidence for {', '.join(conflicts)}"] if conflicts else []
    parts += [f"tensor rule {i['rule']} {i['status']}: {i.get('detail') or i.get('equals')}" for i in issues]
    status = "conflicting" if parts else "collected"
    return stage(status, error="; ".join(parts) or None, summary=ledger["summary"], tensor_issues=issues,
                 unavailable=ledger["unavailable"], implementation=ledger["implementation"],
                 reports=ledger["reports"]), ledger  # fmt: skip


def registry_message(view):
    parts = [f"unregistered layer kind {k}" for k in view["unregistered"]]
    parts += [f"missing operation {op}: {why}" for op, why in view["missing_operations"].items()]
    if not view["layer_kinds"] and not view["unregistered"]:
        parts.append("no layer kinds reported: the mechanism cannot be identified")
    for name, c in view["layer_kinds"].items():
        if c["config_conflicting"]:
            parts.append(f"{name}: conflicting evidence for {', '.join(c['config_conflicting'])}")
        if c["config_missing"]:
            parts.append(f"{name}: missing evidence for {', '.join(c['config_missing'])}")
    return "; ".join(parts)


def hybrid_route(mid, rev):
    """The reviewed hybrid pin for `mid@rev`, if that is how the release admits it."""
    import hybrid

    pin = hybrid.PINS.get(mid)
    return "reader/evidence/hybrid-review.yaml" if pin and pin["revision"] == rev else None


def stage(status, **details):
    return {"status": status, **details}


def attempt(fn):
    try:
        return fn(), None
    except Exception as error:  # every refusal is recorded with its exact message, never swallowed silently
        return None, f"{type(error).__name__}: {error}"


def analysis_stage(record, info, config=None):
    checks = record["checks"]
    failed = [dict(field=c["field"], status=c["status"]) for c in record["review_queue"]]
    verified = sorted(c["field"] for c in checks if c["status"] == "verified" and c["published"])
    unchecked = sorted(c["field"] for c in checks if c["status"] == "single source" and c["published"])
    unconsumed = record["config_coverage"]["unconsumed"]
    # A serialized default counts only at its default value, so classification reads the value from the config.
    kinds = {k: mechanisms.classify_config_key(k, selection.structural_noise, config) for k in unconsumed}
    structural = sorted(k for k, c in kinds.items() if c == "structural")
    code = record["code_scan"]["files"]
    # Python files in the pinned repository that the code scanner never reads (e.g. inference/model.py)
    implementation_files = sorted(f for f in info["files"] if f.endswith(".py") and f not in code)
    return stage(
        "failed" if failed else "passed",
        failed_checks=failed,
        verified_fields=verified,
        unchecked_claims=unchecked,
        code_scanned=code,
        implementation_files_not_scanned=implementation_files,
        unconsumed_structural_keys=structural,
        unconsumed_serialized_defaults=sorted(k for k, c in kinds.items() if c == "default"),
        unconsumed_other_keys=sorted(k for k, c in kinds.items() if c == "noise"),
        layer_kinds=sorted(set(record["facts"].get("layer_types", {}).get("value") or [])),
        notes=record["unchecked_notes"],
    )


def trace(mid, rev, *, folder=None):
    """Every stage from pinned evidence to a Reader specification; each refusal is kept, none stops the trace."""
    from admission import FAMILIES, compile_record
    from archwatch import pipeline, publication
    from catalog import load_catalog
    from specgen import generate

    report = {"checkpoint": f"{mid}@{rev}", "stages": {}}
    s = report["stages"]
    with offline():  # the whole trace, not only evidence loading, runs without network access
        record = config = None
        hybrid_pin = None if folder else hybrid_route(mid, rev)
        if hybrid_pin:
            # Released hybrids are admitted from exact pinned inputs (reader/hybrid.py), not from pipeline.analyze.
            s["evidence"] = stage("other_route", route="hybrid pinned inputs", pin=hybrid_pin)
            s["candidate_v1"] = candidate_v1_stage(mid, rev)
            report["blockers"] = [f"candidate_v1: {s['candidate_v1']['error']}"] if s["candidate_v1"]["error"] else []
            return report, None
        try:
            folder = folder or folder_for(mid, rev)
            with pinned_hub(mid, rev, folder) as info:
                where = str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else folder.name
                s["evidence"] = stage("passed", folder=where, files=analysis_files(info))
                record, err = attempt(lambda: pipeline.analyze(mid, info=info))
                config = hub.get_json(mid, "config.json", revision=rev)
        except (FileNotFoundError, ValueError, OSError) as error:
            s["evidence"] = stage("blocked", error=f"{type(error).__name__}: {error}")
        if record is None:
            if s.get("evidence", {}).get("status") == "passed":
                # A malformed or unsupported checkpoint is a report, never a crash of the whole run.
                s["analysis"] = stage("blocked", error=err)
            # The importer-identity check reads its own pinned evidence, so it is recorded even when this
            # checkpoint's analysis evidence is blocked: a refused revision must never look merely incomplete.
            s["candidate_v1"] = candidate_v1_stage(mid, rev)
            report["blockers"] = [
                f"{name}: {st['error']}"
                for name, st in s.items()
                if st["status"] in ("blocked", "unsupported") and st.get("error")
            ]
            return report, None
        s["analysis"] = analysis_stage(record, info, config)
        values = pipeline.summary_values(record)
        s["registry"] = registry_stage(record, s["analysis"])
        s["claims"], report["ledger"] = claims_stage(mid, rev, folder, record)
        _, err = attempt(lambda: publication.render_values(record))
        s["publication"] = stage("passed" if err is None else "unsupported", error=err)
        _, err = attempt(lambda: publication.render_cache(record["published"]))
        unknown = [
            r["layer_type"] for r in (record["cache"] or {}).get("breakdown", []) if r["grows_per_token_bytes"] is None
        ]
        s["memory"] = stage("passed" if err is None else "unsupported", error=err, layer_kinds_without_rule=unknown)
        family = record["published"].get("model_type")
        _, err = attempt(lambda: compile_record(record, load_catalog()[1]))
        s["admission"] = stage("passed" if err is None else "unsupported", error=err, model_type=family,
                               family_adapter=family in FAMILIES)  # fmt: skip
        spec, err = attempt(lambda: generate(record)) if s["admission"]["status"] == "passed" else (None, "not reached")
        s["specification"] = stage(
            "passed" if spec else ("not_reached" if err == "not reached" else "unsupported"),
            error=None if spec else err,
            graph=sorted(spec["models"][0].get("graph") or {}) if spec else [],
        )
        s["candidate_v1"] = candidate_v1_stage(mid, rev)
        if s["candidate_v1"]["status"] not in {
            "replay",
            "approved_record",
        }:  # no reviewed replay: try admission by registry composition
            s["composition"] = composition_stage(mid, rev, folder, report, record)
    report["counts"] = {k: values.get(k) for k in ("params_total", "params_mtp", "params_active", "num_layers")}
    report["missing_operations"] = s["registry"]["missing_operations"]
    report["blockers"] = [
        f"{name}: {st['error']}"
        for name, st in s.items()
        if st.get("status") in ("unsupported", "blocked", "conflicting", "evidence_incomplete", "refused", "held")
        and st.get("error")
    ]
    return report, record


def composition_stage(mid, rev, folder, report, record):
    """Phase 6D.4: admission of an unseen checkpoint by registered mechanisms (tools/compose.py), offline."""
    import compose

    result, err = attempt(lambda: compose.compose(mid, rev, folder=folder, report=report, record=record))
    if result is None:
        return stage("blocked", error=err)
    if result["status"] == "composed":
        return stage("composed", error=None, composition=result["composition"], reference=sorted(result["reference"]),
                     manifest_adapter=result["manifest"]["adapter"])  # fmt: skip
    return stage(result["status"], error=f"{result['gate']}: {'; '.join(result['reasons'])}", gate=result["gate"],
                 missing_operations=result.get("missing_operations", {}))  # fmt: skip


def candidate_v1_stage(mid, rev):
    """Invoke the reviewed 6B importer for this checkpoint and prove it imported and compiled exactly `mid@rev`.

    The importer reads its own pinned evidence, so a request for another revision must never borrow its success.
    """
    import replay_adapters

    from release_policy import approved_records, snapshots
    from specgen import generate

    for entry in snapshots().values():
        if (mid, rev) == (entry["id"], entry["revision"]):
            return stage("approved_record", importer="snapshot", error=None)
    for record in approved_records():
        if (mid, rev) == (record["id"], record["source_commit"]):
            spec, err = attempt(lambda: generate(record))
            if spec and spec["models"][0]["revision"] == rev:
                return stage("approved_record", importer="specgen", error=None)
            return stage("blocked", importer="specgen", error=err or "wrong revision")
    route = replay_adapters.importer(mid)
    if route is None:
        return stage("unsupported", importer="replay_adapters.importer",
                     error="no reviewed candidate-v1 route: the importer replays only the frozen 6B cohort")  # fmt: skip
    build, compile_spec = route
    manifest, err = attempt(build)
    if manifest is None:
        return stage("unsupported", importer="build", error=err)
    pinned = manifest["checkpoint"]
    if (pinned["repo"], pinned["revision"]) != (mid, rev):
        return stage("unsupported", importer="build", review=manifest["review"]["status"],
                     error=f"importer evidence is {pinned['repo']}@{pinned['revision']}, not the requested {mid}@{rev}")  # fmt: skip
    spec, err = attempt(lambda: compile_spec(yaml.safe_dump(manifest, sort_keys=False)))
    if spec is None:
        return stage("unsupported", importer="compile", error=err, review=manifest["review"]["status"])
    entry = spec["models"][0]
    if (entry["id"], entry.get("revision")) != (mid, rev):
        return stage("unsupported", importer="compile", review=manifest["review"]["status"],
                     error=f"compiled {entry['id']}@{entry.get('revision')}, not the requested {mid}@{rev}")  # fmt: skip
    return stage("replay", importer="compile", review=manifest["review"]["status"], error=None)


def probe_with_family(record, family):
    """Diagnostic only: relabel the model type in memory to see which check fails after the adapter refusal."""
    from admission import compile_record
    from catalog import load_catalog

    relabelled = json.loads(json.dumps(record))
    relabelled["published"]["model_type"] = family
    _, err = attempt(lambda: compile_record(relabelled, load_catalog()[1]))
    return err


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("resolve")
    r.add_argument("query", nargs="+")
    r.add_argument("--allow-unofficial", action="store_true")
    p = sub.add_parser("pin")
    p.add_argument("checkpoint")
    c = sub.add_parser("collect", help="online, bounded: pin every evidence source for a pinned checkpoint")
    c.add_argument("checkpoint")
    c.add_argument("--replace", action="store_true", help="collect again over existing evidence")
    e = sub.add_parser("evidence", help="offline: the per-claim evidence ledger")
    e.add_argument("checkpoint")
    e.add_argument("--claims", action="store_true", help="print every claim, not only the summary")
    k = sub.add_parser("compose", help="offline: admission by registry composition (tools/compose.py)")
    k.add_argument("checkpoint")
    k.add_argument("--yaml", action="store_true", help="print the generated specification YAML only")
    t = sub.add_parser("trace")
    t.add_argument("checkpoint")
    t.add_argument("--probe-family", help="diagnostic: relabel model_type to expose the next refusal")
    args = parser.parse_args(argv)
    if args.command == "resolve":
        out = [asdict(x) for x in resolve_many(args.query, allow_unofficial=args.allow_unofficial)]
    else:
        m = REQUEST.fullmatch(args.checkpoint)
        if not m or not m["rev"]:
            parser.error("expected org/name@<40-hex sha>")
        if args.command == "pin":
            out = {"pinned": str(pin(m["repo"], m["rev"]).relative_to(ROOT))}
        elif args.command == "collect":
            import claim_sources as collect_evidence

            index = collect_evidence.collect(m["repo"], m["rev"], evidence_folder(m["repo"], m["rev"]),
                                             replace=args.replace)  # fmt: skip
            statuses = [s["status"] for s in index["sources"]]
            out = {"checkpoint": index["checkpoint"], "sources": {k: statuses.count(k) for k in sorted(set(statuses))},
                   "links": len(index["links"])}  # fmt: skip
        elif args.command == "compose":
            import compose

            result = compose.compose(m["repo"], m["rev"])
            if args.yaml and result["status"] == "composed":
                print(result["yaml"], end="")
                return
            out = {k: v for k, v in result.items() if k not in ("yaml", "specification")}
        elif args.command == "evidence":
            report, _ = trace(m["repo"], m["rev"])
            out = report.get("ledger") if args.claims and report.get("ledger") else report["stages"].get("claims")
        else:
            out, record = trace(m["repo"], m["rev"])
            out.pop("ledger", None)  # `evidence --claims` prints it
            if args.probe_family and record:
                out["probe"] = {
                    "relabelled_as": args.probe_family,
                    "next_refusal": probe_with_family(record, args.probe_family),
                }
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
