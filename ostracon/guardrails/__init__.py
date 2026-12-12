"""Guardrails: the checks that bound what the agents can do and how long they can run.

Modules:

    paths      which paths a model may write (reserved pytest files, escaping paths)
    budget     the run budgets, when they are spent, and the refusal of new generation
    recovery   the rejected snapshot kept when a run is stopped part way

These modules are pure. They import only the standard library and ostracon.state,
and do no I/O.
"""
