# Ostracon

Ostracon is a multi-agent system that tries to turn a plain-English request into a tested Python
command-line tool. A Planner, a blind Test Author, a Developer, a sandboxed Executor and a
rule-based Reviewer work in a graph with a repair loop and a replan loop, and every run ends
**shipped**, **unverified** or **rejected**.

## How it works

```mermaid
flowchart LR
    R([request]) --> P[Planner]
    P -->|spec ready| T[Test Author]
    P -->|too ambiguous: ask| Q([clarifying questions])
    T -->|suite frozen, or none valid| D[Developer]
    D -->|code| X[Executor]
    D -->|no suite to run| Z[Exit]
    X -->|tests fail: repair| D
    X -->|green, stuck or budget spent| V[Reviewer]
    V -->|accept| Z
    V -->|reject: replan| P
    V -->|reject, no replan left| H([halted])
    Z --> O([shipped / unverified / rejected])
```

| Node | Model? | What it does |
|---|---|---|
| Planner | yes | Turns the request into a spec and a plan, or asks clarifying questions. |
| Test Author | yes | Writes acceptance tests from the spec alone. It never reads the code, so a green suite is not the Developer grading its own work. A suite is frozen only after it fails against an empty tool. |
| Developer | yes | Writes the code, then patches it from the Executor's failure report. |
| Executor | no | Runs the frozen suite against the code in a Docker sandbox (no network, memory and process limits, read-only) and reports what happened. |
| Reviewer | no | Rule-based checks at decision points only: accepts, or rejects and sends the run back to the Planner. |
| Exit | no | Packages the files and records the run's verdict. With no validated suite the code ships as **unverified**, never as shipped. |

Two loops make B3. The inner repair loop (Executor to Developer) is bounded by a repair budget and
stops early when the same failure fingerprint keeps repeating. The outer replan loop (Reviewer to Planner)
is bounded by a replan budget. B2 is the same five nodes with no back-edges, and B0 is a single
model call. Every routing decision is a pure function in `ostracon/routing.py`, and `ostracon/graph.py`
wires the nodes and logs each decision with its reason and evidence.

## Repository layout

| Path | What it is |
|---|---|
| `ostracon/` | The system: `nodes.py` (the nodes), `routing.py` (routing decisions), `graph.py` (B0, B2 and B3), `state.py` (the shared state), `budget.py` (stopping conditions), `executor/` (sandbox and pytest-output parser), `llm.py` (mock, Ollama and OpenAI-compatible model adapters). |
| `eval/` | The evaluation harness, the 48 tasks, and the final results with the script that prints their tables. See [`eval/README.md`](eval/README.md). |
| `ui/` | The Streamlit console (`app.py`) and its recorded runs (`examples/`). |
| `tests/` | The pytest suite. It uses fake models only. |
| `docker/` | The sandbox image the Executor runs tests in. |
| `docs/img/` | The results figure and the script that draws it. |
| `.github/workflows/` | CI: lint, type check, tests with coverage, smoke runs of every rung and of the harness, a secret scan. |

## Result

On 48 fresh held-out tasks (model `qwen2.5-coder:14b`), scored by sealed reference tests that no
agent sees:

| Configuration | Solved |
|---|---|
| B0: one model call, no tools | 17 of 48 |
| B2: the five nodes, no loops | 12 of 48 |
| B3: the five nodes with repair and replan loops (Ostracon) | 13 of 48 |

None of the paired differences is statistically significant (exact McNemar p from 0.125 to 1.0).
The numbers come from [`eval/results/analysis_output.txt`](eval/results/analysis_output.txt),
which [`eval/results/analysis.py`](eval/results/analysis.py) prints from the per-task results in
`eval/results/final_fresh48.json`. The run used an earlier commit of this code, recorded in that
file; this repository keeps the parts that run B0, B2 and B3.

![Results of the final run](docs/img/results.svg)

## Run it

Python 3.11 or 3.12.

```
python -m venv .venv
. .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -c requirements.lock -e ".[dev,ui]"
```

**Console.** `streamlit run ui/app.py` opens a chat console. It shows eight recorded runs from the
final run (`ui/examples/`), and it runs Ostracon in mock mode (scripted replies, no model, no
Docker). Real runs need [Ollama](https://ollama.com) with a model pulled, and Docker with the
sandbox image (`make sandbox`).

**Command line.** `python -m ostracon.run "a tool that renames files by pattern"` runs B3 in mock
mode. Add `--rung b0` or `--rung b2` for the baselines, `--explain` to print each routing decision,
and `--mode ollama` to use a real model.

**Tests.**

```
python -m pytest
ruff check ostracon eval tests ui docs/img
mypy ostracon
```

The tests use fake models only. Tests that need Docker skip when it is not running.

**Evaluation harness.** `make smoke` runs the harness over the 48 tasks in `eval/tasks/` in mock
mode. It checks the harness and measures nothing. See [`eval/README.md`](eval/README.md).

## Licence

MIT. See [`LICENSE`](LICENSE).
