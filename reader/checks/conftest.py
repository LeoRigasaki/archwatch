"""A partial PR run is opt-in. Normal qualification always requires pinned evidence."""

import pytest


def pytest_addoption(parser):
    parser.addoption("--public-reader", action="store_true", help="omit gated checkpoint checks on public CI")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--public-reader"):
        return
    for item in items:
        name = item.name
        if "gemma-3-" in name or "gemma3" in name or name in {"test_matrix_is_generated", "test_pinned_inputs_verify"}:
            item.add_marker(pytest.mark.skip(reason="partial public CI, gated Gemma 3 evidence required"))
