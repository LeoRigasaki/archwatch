"""Shared test configuration.

* Legacy reference fixtures are built outside the release directory (session fixture below).
* Network guard: tests may only connect to loopback (local PostgreSQL, local preview servers). Remote hosts are
  refused unless ARCHWATCH_FETCH_EVIDENCE=1 explicitly allows evidence downloads. No test contacts a model provider.
* Evidence: tests marked ``evidence`` need local files outside the repository. When such a file is simply absent
  (``evidence_status.MissingEvidence``) the test is reported as skipped with the missing item, and listed in a
  summary. With ARCHWATCH_REQUIRE_EVIDENCE=1 the same condition is a failure. Changed or stale evidence always fails.
"""

import importlib.util
import ipaddress
import os
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tools"))
from evidence_status import MissingEvidence  # noqa: E402

REQUIRE = os.environ.get("ARCHWATCH_REQUIRE_EVIDENCE") == "1"
ALLOW_REMOTE = os.environ.get("ARCHWATCH_FETCH_EVIDENCE") == "1"
MISSING = []


def _loopback(host):
    if host in ("localhost", "", None):
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


class RemoteNetworkRefused(ConnectionRefusedError):
    pass


def _guard():
    real_connect, real_getaddrinfo = socket.socket.connect, socket.getaddrinfo

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _loopback(address[0]):
            raise RemoteNetworkRefused(f"tests may not contact {address[0]} (ARCHWATCH_FETCH_EVIDENCE=1 allows it)")
        return real_connect(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if isinstance(host, bytes):
            host = host.decode()
        if not _loopback(host):
            raise RemoteNetworkRefused(f"tests may not resolve {host} (ARCHWATCH_FETCH_EVIDENCE=1 allows it)")
        return real_getaddrinfo(host, *args, **kwargs)

    socket.socket.connect, socket.getaddrinfo = connect, getaddrinfo


if not ALLOW_REMOTE:
    _guard()


def pytest_collection_modifyitems(config, items):
    skip = pytest.mark.skip(reason="live provider tests never run in the offline suite")
    for item in items:
        if item.get_closest_marker("live_provider"):
            item.add_marker(skip)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is None or not call.excinfo.errisinstance(MissingEvidence):
        return
    if not item.get_closest_marker("evidence"):
        return  # an unmarked test that needs evidence is a defect in the test: it fails
    message = str(call.excinfo.value)
    MISSING.append((item.nodeid, message))
    if not REQUIRE:
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, f"missing evidence: {message}")


def pytest_terminal_summary(terminalreporter):
    if not MISSING:
        return
    verb = "FAILED (ARCHWATCH_REQUIRE_EVIDENCE=1)" if REQUIRE else "skipped"
    terminalreporter.section(f"missing local evidence: {len(MISSING)} tests {verb}")
    for nodeid, message in MISSING:
        terminalreporter.line(f"{nodeid}: {message}")


@pytest.fixture(scope="session", autouse=True)
def built_site():
    spec = importlib.util.spec_from_file_location("site_build_for_tests", ROOT / "reference_pages.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()
