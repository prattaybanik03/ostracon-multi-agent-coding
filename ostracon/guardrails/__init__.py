"""Guardrails: the checks that bound what the agents can do and how long they can run.

Modules:

    paths        which paths a model may write: only Python files under tool/, never
                 tests/, reserved pytest files or escaping paths, in any host spelling
    containment  how model-written code runs: Docker limits, the pytest command, the
                 runner environment, and when a run counts as contained
    sandbox      runs the frozen suite in Docker under the containment policy
    budget       the run budgets, when they are spent, and the refusal of new generation
    recovery     the rejected snapshot kept when a run is stopped part way
    oracle_gate  whether a candidate test suite is fit to freeze, judged from its run
                 against an empty tool
    review_gate  the Reviewer's checks on a finished run, the kind of a failure, and
                 whether a rejection may be replanned
    plan_gate    the shape of the Planner's reply, the user's exact words on the spec,
                 the clarification stop, and which Developer files the plan allows
    oscillation  when a repeated failure stops the repair loop, and how a repair is
                 sampled after a repeat
    exposure     who may start a real-model run from the web console: the password
                 check, the exposed bind, and the Docker lock on a shared console

Every module except sandbox is pure. The pure modules import only the standard
library, ostracon.state and other pure modules in this package, and do no I/O.
sandbox is the one adapter: it applies the containment policy through Docker and
the file system.
"""
