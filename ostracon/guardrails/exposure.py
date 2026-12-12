"""The console exposure policy: who may start a real-model run from the web console.

A real-model run executes code a model wrote. On a console only this computer can
reach, that is the owner's choice. Once other people can reach the console, two
rules hold:

    - a real-model run needs the console password, and a console published beyond
      this computer with no password offers no real-model runs at all;
    - the model's code runs only in the Docker sandbox. A visitor cannot switch the
      sandbox off, and with no Docker engine real-model runs are off.

    password_matches  constant-time check of an entered password
    is_exposed        whether a bind address reaches beyond this computer
    ConsolePolicy     what the console offers for one set of facts

ui/app.py reads the facts (environment, session, Docker, model server), draws the
widgets from this policy, and checks Docker again just before a real run starts.

Pure functions, no I/O.
"""
from __future__ import annotations

import hmac
from dataclasses import dataclass

# Bind addresses that only this computer can reach. Any other value, including an
# empty one or a different spelling, counts as exposed.
LOCAL_BINDS = frozenset({"127.0.0.1", "localhost", "::1"})

NO_MODEL_SERVER = ("No model server is reachable here, so the console offers mock mode and the "
                   "recorded real runs (sidebar). Run it locally with Ollama to use real models.")
EXPOSED_WITHOUT_PASSWORD = ("This console is published beyond this computer with no password, "
                            "so real-model runs are off. Set OSTRACON_UI_PASSWORD to turn them on.")
NO_DOCKER_WHILE_SHARED = ("Docker is not running here, so real-model runs of Ostracon are off on a "
                          "shared console: the code a model writes would run on this computer.")
DOCKER_STOPPED = ("Docker is not answering, so this real-model run was not started: on a "
                  "shared console the code a model writes only runs in a container.")
DOCKER_HELP_SHARED = "always on while the console is shared"
DOCKER_HELP_PRIVATE = "off: generated code runs on this machine, uncontained"
DOCKER_HELP_MISSING = "no Docker engine here: tests run on this machine (local sandbox)"


def password_matches(entered: str, password: str) -> bool:
    """True if a password is set and `entered` equals it.

    The comparison is constant-time and runs on UTF-8 bytes, because
    hmac.compare_digest raises on a str that is not ASCII. An unset password
    matches nothing, not even an empty entry.
    """
    return bool(password) and hmac.compare_digest(entered.encode("utf-8"),
                                                  password.encode("utf-8"))


def is_exposed(bind: str) -> bool:
    """True if the console's bind address can be reached from other computers."""
    return bind not in LOCAL_BINDS


@dataclass(frozen=True)
class ConsolePolicy:
    """What the console offers, from five facts.

    password_set  OSTRACON_UI_PASSWORD is set
    exposed       the bind address reaches beyond this computer
    has_docker    a Docker client is installed here
    model_server  a model server answered
    unlocked      this session entered the right password
    """

    password_set: bool
    exposed: bool
    has_docker: bool
    model_server: bool
    unlocked: bool

    @property
    def shared(self) -> bool:
        """Other people may reach the console: a password is set or the bind is exposed."""
        return self.password_set or self.exposed

    @property
    def real_models_unlocked(self) -> bool:
        """A model server answers and this user may use it.

        With a password set, the session must have entered it. With none, only a
        console this computer alone can reach is unlocked.
        """
        if not self.model_server:
            return False
        return self.unlocked if self.password_set else not self.exposed

    @property
    def sandbox_ok(self) -> bool:
        """The model's code would run where the rules allow: in Docker, or on a private console."""
        return self.has_docker or not self.shared

    @property
    def real_runs_allowed(self) -> bool:
        """The user may start a real-model run."""
        return self.real_models_unlocked and self.sandbox_ok

    @property
    def ask_password(self) -> bool:
        """Show the password field: a password could unlock real-model runs, and has not yet."""
        return (self.model_server and not self.real_models_unlocked
                and not (self.exposed and not self.password_set))

    @property
    def docker_switchable(self) -> bool:
        """The user may switch the Docker sandbox off: Docker exists and the console is private."""
        return self.has_docker and not self.shared

    @property
    def docker_locked_on(self) -> bool:
        """Tests must run in Docker whatever the toggle says."""
        return self.shared and self.has_docker

    @property
    def model_server_note(self) -> str | None:
        """Why only mock mode and recorded runs are offered, if no model server answers."""
        return None if self.model_server else NO_MODEL_SERVER

    @property
    def exposure_warning(self) -> str | None:
        """Why real-model runs are off on a console published with no password."""
        if self.model_server and self.exposed and not self.password_set:
            return EXPOSED_WITHOUT_PASSWORD
        return None

    @property
    def docker_warning(self) -> str | None:
        """Why an unlocked user still cannot start a real-model run: no Docker while shared."""
        if self.real_models_unlocked and not self.sandbox_ok:
            return NO_DOCKER_WHILE_SHARED
        return None

    @property
    def docker_help(self) -> str:
        """The help text for the Docker toggle."""
        if not self.has_docker:
            return DOCKER_HELP_MISSING
        return DOCKER_HELP_SHARED if self.shared else DOCKER_HELP_PRIVATE
