"""Unit tests for the console exposure policy in ostracon/guardrails/exposure.py.

tests/test_ui_unified.py and tests/test_regressions.py drive the real console
through AppTest. These tests check the policy on its own, for every combination
of its five facts.
"""
import ast
import dataclasses
import hmac
import sys
from itertools import product
from pathlib import Path

import pytest

from ostracon.guardrails import exposure
from ostracon.guardrails.exposure import (
    DOCKER_HELP_MISSING,
    DOCKER_HELP_PRIVATE,
    DOCKER_HELP_SHARED,
    EXPOSED_WITHOUT_PASSWORD,
    NO_DOCKER_WHILE_SHARED,
    NO_MODEL_SERVER,
    ConsolePolicy,
    is_exposed,
    password_matches,
)

FACTS = ("password_set", "exposed", "has_docker", "model_server", "unlocked")
ALL_FACTS = list(product((False, True), repeat=5))
NOTICES = {"none": None, "no-server": NO_MODEL_SERVER, "exposed": EXPOSED_WITHOUT_PASSWORD,
           "no-docker": NO_DOCKER_WHILE_SHARED}

# The full decision table. Facts: password set, exposed bind, Docker installed, model
# server up, session unlocked. Outcomes: real-model runs allowed, password field shown,
# Docker forced on, Docker toggle open to the user, and the one notice shown.
TABLE = [
    # pw     exp    docker server unlock   real   ask    locked switch notice
    ((False, False, False, False, False), (False, False, False, False, "no-server")),
    ((False, False, False, False, True),  (False, False, False, False, "no-server")),
    ((False, False, False, True,  False), (True,  False, False, False, "none")),
    ((False, False, False, True,  True),  (True,  False, False, False, "none")),
    ((False, False, True,  False, False), (False, False, False, True,  "no-server")),
    ((False, False, True,  False, True),  (False, False, False, True,  "no-server")),
    ((False, False, True,  True,  False), (True,  False, False, True,  "none")),
    ((False, False, True,  True,  True),  (True,  False, False, True,  "none")),
    ((False, True,  False, False, False), (False, False, False, False, "no-server")),
    ((False, True,  False, False, True),  (False, False, False, False, "no-server")),
    ((False, True,  False, True,  False), (False, False, False, False, "exposed")),
    ((False, True,  False, True,  True),  (False, False, False, False, "exposed")),
    ((False, True,  True,  False, False), (False, False, True,  False, "no-server")),
    ((False, True,  True,  False, True),  (False, False, True,  False, "no-server")),
    ((False, True,  True,  True,  False), (False, False, True,  False, "exposed")),
    ((False, True,  True,  True,  True),  (False, False, True,  False, "exposed")),
    ((True,  False, False, False, False), (False, False, False, False, "no-server")),
    ((True,  False, False, False, True),  (False, False, False, False, "no-server")),
    ((True,  False, False, True,  False), (False, True,  False, False, "none")),
    ((True,  False, False, True,  True),  (False, False, False, False, "no-docker")),
    ((True,  False, True,  False, False), (False, False, True,  False, "no-server")),
    ((True,  False, True,  False, True),  (False, False, True,  False, "no-server")),
    ((True,  False, True,  True,  False), (False, True,  True,  False, "none")),
    ((True,  False, True,  True,  True),  (True,  False, True,  False, "none")),
    ((True,  True,  False, False, False), (False, False, False, False, "no-server")),
    ((True,  True,  False, False, True),  (False, False, False, False, "no-server")),
    ((True,  True,  False, True,  False), (False, True,  False, False, "none")),
    ((True,  True,  False, True,  True),  (False, False, False, False, "no-docker")),
    ((True,  True,  True,  False, False), (False, False, True,  False, "no-server")),
    ((True,  True,  True,  False, True),  (False, False, True,  False, "no-server")),
    ((True,  True,  True,  True,  False), (False, True,  True,  False, "none")),
    ((True,  True,  True,  True,  True),  (True,  False, True,  False, "none")),
]


def _policy(facts: tuple[bool, ...]) -> ConsolePolicy:
    return ConsolePolicy(**dict(zip(FACTS, facts, strict=True)))


def _notices(policy: ConsolePolicy) -> list[str]:
    shown = [policy.model_server_note, policy.exposure_warning, policy.docker_warning]
    return [text for text in shown if text is not None]


def _id(facts: tuple[bool, ...]) -> str:
    return "-".join(name if value else "no_" + name for name, value in zip(FACTS, facts, strict=True))


# --- the decision table -------------------------------------------------------------------------

def test_the_table_covers_every_combination_once():
    assert sorted(facts for facts, _ in TABLE) == sorted(ALL_FACTS)
    assert len(TABLE) == 32


@pytest.mark.parametrize(("facts", "expected"), TABLE, ids=[_id(f) for f, _ in TABLE])
def test_each_combination_gives_the_recorded_decision(facts, expected):
    real, ask, locked, switch, notice = expected
    policy = _policy(facts)
    assert policy.real_runs_allowed is real
    assert policy.ask_password is ask
    assert policy.docker_locked_on is locked
    assert policy.docker_switchable is switch
    assert _notices(policy) == ([] if NOTICES[notice] is None else [NOTICES[notice]])


# --- the security rules, each checked over every combination -------------------------------------

@pytest.mark.parametrize("facts", ALL_FACTS, ids=_id)
def test_the_security_rules_hold_for_every_combination(facts):
    policy = _policy(facts)
    password_set, exposed, has_docker, model_server, unlocked = facts
    shared = password_set or exposed
    assert policy.shared is shared
    if policy.real_runs_allowed:
        # a real-model run needs a model server and Docker on any shared console
        assert model_server
        assert has_docker or not shared
        # a password console needs the password; a published one with no password never allows it
        assert unlocked or not password_set
        assert password_set or not exposed
    if shared and has_docker:
        # a visitor can neither switch the sandbox off nor see it off
        assert policy.docker_locked_on and not policy.docker_switchable
    if not shared:
        assert not policy.docker_locked_on
    # the password field never shows where a password could not help
    if policy.ask_password:
        assert password_set and model_server and not unlocked
    # the session flag only matters when a password is set
    if not password_set:
        flipped = dataclasses.replace(policy, unlocked=not unlocked)
        assert flipped.real_runs_allowed is policy.real_runs_allowed


@pytest.mark.parametrize(("has_docker", "shared", "expected"), [
    (False, False, DOCKER_HELP_MISSING),
    (False, True, DOCKER_HELP_MISSING),
    (True, False, DOCKER_HELP_PRIVATE),
    (True, True, DOCKER_HELP_SHARED),
])
def test_the_docker_help_says_why_the_toggle_is_set(has_docker, shared, expected):
    for password_set, exposed in product((False, True), repeat=2):
        if (password_set or exposed) is not shared:
            continue
        for model_server, unlocked in product((False, True), repeat=2):
            policy = ConsolePolicy(password_set, exposed, has_docker, model_server, unlocked)
            assert policy.docker_help == expected


def test_the_policy_is_frozen():
    policy = ConsolePolicy(True, True, True, True, False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.unlocked = True  # type: ignore[misc]


# --- the password check -------------------------------------------------------------------------

@pytest.mark.parametrize(("entered", "password", "expected"), [
    ("s3cret", "s3cret", True),
    ("s3cret ", "s3cret", False),
    ("S3cret", "s3cret", False),
    ("", "s3cret", False),
    ("", "", False),                               # no password set: nothing unlocks
    ("anything", "", False),
    ("p" + chr(228) + "ss", "p" + chr(228) + "ss", True),
    ("pass", "p" + chr(228) + "ss", False),
    (chr(0x2192) + "x", "p" + chr(228) + "ss", False),
    ("\U0001f512", "\U0001f512", True),
])
def test_password_matches_only_the_exact_password(entered, password, expected):
    assert password_matches(entered, password) is expected


def test_password_matches_does_not_raise_on_text_that_compare_digest_rejects():
    with pytest.raises(TypeError):
        hmac.compare_digest(chr(228), chr(228))
    assert password_matches(chr(228), chr(228))


# --- the bind address ---------------------------------------------------------------------------

@pytest.mark.parametrize("bind", ["127.0.0.1", "localhost", "::1"])
def test_loopback_binds_are_not_exposed(bind):
    assert not is_exposed(bind)


@pytest.mark.parametrize("bind", ["0.0.0.0", "::", "192.168.1.20", "example.org", "",
                                  "LOCALHOST", " 127.0.0.1", "127.0.0.2"])
def test_every_other_bind_counts_as_exposed(bind):
    # unknown spellings fail closed
    assert is_exposed(bind)


# --- purity -------------------------------------------------------------------------------------

def test_the_exposure_policy_imports_only_the_standard_library():
    tree = ast.parse(Path(exposure.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "the policy must not import other ostracon modules"
            imported.add((node.module or "").split(".")[0])
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}
