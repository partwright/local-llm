"""Options, markers and the HTTP client for the conformance suite: a live server, not a fake."""

from __future__ import annotations

import os
from collections.abc import Iterator
from enum import StrEnum

import httpx
import pytest

TIMEOUT_S = 600.0  # a cold load on the phone reads gigabytes from flash
MARKERS = {
    "mac_only": "only the Mac serves it (Anthropic, Responses); skipped on the phone targets",
    "coderote_gap": "both hosts must serve it, today's coderote gate does not: xfail there",
}


class Target(StrEnum):
    MAC = "mac"  # local-llm on the Mac
    PHONE = "phone"  # local-llm on the phone: everything but the Mac's extras
    CODEROTE = "coderote"  # today's coderote :local-server gate, the gaps expected


def pytest_addoption(parser: pytest.Parser) -> None:
    g = parser.getgroup("conformance")
    g.addoption("--base-url", default=os.environ.get("LOCAL_LLM_URL", "http://127.0.0.1:11434"))
    g.addoption("--token", default=os.environ.get("LOCAL_LLM_TOKEN", ""))
    g.addoption("--model", default=os.environ.get("LOCAL_LLM_MODEL", ""))
    g.addoption(
        "--target",
        default=os.environ.get("LOCAL_LLM_TARGET", Target.MAC),
        choices=[t.value for t in Target],
    )


def pytest_configure(config: pytest.Config) -> None:
    for name, about in MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {about}")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    target = Target(config.getoption("--target"))
    for item in items:
        if target != Target.MAC and item.get_closest_marker("mac_only"):
            item.add_marker(pytest.mark.skip(reason=f"mac only, target {target}"))
        if target == Target.CODEROTE and item.get_closest_marker("coderote_gap"):
            item.add_marker(pytest.mark.xfail(reason="coderote gap", strict=True))


@pytest.fixture(scope="session")
def target(pytestconfig: pytest.Config) -> Target:
    return Target(pytestconfig.getoption("--target"))


@pytest.fixture(scope="session")
def model(pytestconfig: pytest.Config) -> str:
    name = str(pytestconfig.getoption("--model"))
    if not name:
        pytest.exit("--model (or LOCAL_LLM_MODEL): a small model the server has", returncode=2)
    return name


@pytest.fixture(scope="session")
def token(pytestconfig: pytest.Config) -> str:
    return str(pytestconfig.getoption("--token"))


@pytest.fixture(scope="session")
def base_url(pytestconfig: pytest.Config) -> str:
    return str(pytestconfig.getoption("--base-url")).rstrip("/")


@pytest.fixture(scope="session")
def client(base_url: str, token: str) -> Iterator[httpx.Client]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(base_url=base_url, headers=headers, timeout=TIMEOUT_S) as c:
        yield c
