# Ostracon

A multi-agent workflow that turns a plain-English request into a tested Python command-line tool,
and an evaluation of whether its extra agents were worth their cost.

Multi-agent systems cost more to run than a single model call. Anthropic reported that in its data
"multi-agent systems use about 15× more tokens than chats", and that for its research system the
extra spend paid off. Whether it pays off when the job is writing code, with a small model on local
hardware, is a separate question, and it matters to any team deciding how much to spend per task.

Ostracon puts that question to a coding workflow. On 48 **held-out** tasks (written before the
final run and not used for tuning), scored by hidden tests that no agent saw, one model call solved
17 and the full multi-agent system solved 13, using about 23.5 times the tokens (12,064.9 against
512.8 per run on average). With 48 tasks the gap is not statistically significant (p = 0.29 on an
exact **McNemar test**, which compares the tasks only one of the two solved), but it did not point
towards the agents.

This repository holds the system, its guardrails (model-written code runs only in a locked-down
Docker container, and plain code, not a model, decides what ships), the evaluation harness, the 48
tasks and the per-task results. The main lesson turned out to be about trust: the full system's own
"shipped" label was right for only 6 of the 21 runs that carried it.

[![Captioned demo: a recorded run the system shipped that passed 8 of 10 sealed tests, a run stopped by the oscillation guard, and an integrity veto in mock mode](docs/img/demo.gif)](docs/demo.mp4)

*An 86-second captioned demo with no sound. [Full-quality video (MP4)](docs/demo.mp4) ·
[Live console](https://ostracon-console.onrender.com/)*

## At a glance

| | |
|---|---|
| **Question** | For turning a request into a working Python tool, do three model agents with repair and replan loops solve more tasks than one model call, and is the extra cost worth it? |
| **Answer** | Not in our run. One call solved 17 of 48 tasks at 512.8 tokens per run; the full system solved 13 of 48 at 12,064.9. The loops added one solved task over the same pipeline without them (13 against 12, p = 1.0). |
| **The catch** | One local model (qwen2.5-coder:14b), one seed, 48 tasks: too few to detect a modest difference in either direction. |
| **Try it** | The [live console](https://ostracon-console.onrender.com/), or `streamlit run ui/app.py`: eight recorded runs from the final evaluation, and a mock mode with no model and no keys. |
| **Built by** | Prattay Banik (system and evaluation), with teammates Alexander Forster and Liam Healey, as a COS30018 group assignment at Swinburne University of Technology. See [Credits](#credits-licence-and-citation). |

## Contents

1. [Background and the question](#background-and-the-question)
2. [What we built](#what-we-built)
3. [The guardrails](#the-guardrails)
4. [How we tested it](#how-we-tested-it)
5. [Results](#results)
6. [What went wrong](#what-went-wrong)
7. [What this does not show](#what-this-does-not-show)
8. [What we'd recommend](#what-wed-recommend)
9. [Run it](#run-it)
10. [Where the numbers come from](#where-the-numbers-come-from)
11. [Outlook](#outlook)
12. [Credits, licence and citation](#credits-licence-and-citation)
13. [References](#references)

## Background and the question

Anthropic's account of its multi-agent research system [1] puts a price on the approach: "agents
typically use about 4× more tokens than chat interactions, and multi-agent systems use about 15×
more tokens than chats". It warns that "these architectures burn through tokens fast", and reports
that a system with an Opus 4 lead and Sonnet 4 subagents "outperformed single-agent Claude Opus 4 by
90.2% on our internal research eval." That setting is open-ended research with frontier models, not
coding with a small local model.

We asked two questions. Does a pipeline of specialised agents, with a loop that repairs failing code
and a loop that redesigns the plan, solve more coding tasks than one model call? And when the system
says its own output is done, how often is it right?

We found Anthropic's report, and the research below, only after our run, so none of it shaped the
study. The research points the same way; the results section says where each setting differs.

- **Cemri et al.** [3] open with the observation that multi-agent gains "on popular benchmarks are
  often minimal", citing other work, and name weak task verification as one of three failure types.
- **Kapoor et al.** [4] found that complex coding agents on HumanEval did not beat simple baselines
  that retry or escalate: "For substantially similar accuracy, the cost can differ by almost two
  orders of magnitude".
- **Kim et al.** [5], a controlled preprint study of single-agent and multi-agent designs, report
  that "SWE-bench Verified shows slight degradation across all MAS architectures (from -15% to
  -2%)".
- **Olausson et al.** [6] studied self-repair in code generation: "when the cost of carrying out
  repair is taken into account, performance gains are often modest".

## What we built

```mermaid
flowchart LR
    R([request]) --> P[Planner]
    P -->|too ambiguous| Q([clarifying questions])
    P -->|spec and plan| T[Test Author]
    T -->|suite frozen, or no valid suite| D[Developer]
    D -->|code| X[Executor]
    D -->|no suite to run| Z[Exit]
    X -->|tests fail: repair| D
    X -->|green, stuck or budget spent| V[Reviewer]
    V -->|accept, or error case untested| Z
    V -->|reject: replan| P
    V -->|reject, no replan left, or veto| H([rejected])
    Z --> O([shipped or unverified])
```

| Node | Model? | What it does |
|---|---|---|
| Planner | yes | Turns the request into a spec and a file plan, or asks clarifying questions. |
| Test Author | yes | Writes acceptance tests from the spec alone, never the code. A suite is **frozen** (stored and hashed, so every later execution uses the same tests) only after it fails against an empty tool. |
| Developer | yes | Writes the code, then patches it from the Executor's failure report. |
| Executor | no | Runs the frozen suite against the code in a Docker sandbox and reports what happened. |
| Reviewer | no | Rule-based checks at decision points only: accepts, or rejects with a stated reason. |
| Exit | no | Packages the files and records the verdict. |

Every run that gets past planning ends with one of three verdicts (a request too ambiguous to build
stops early with clarifying questions). **Shipped**: the frozen suite passed and the Reviewer
accepted. **Unverified**: code was written, but no valid suite existed to check it, or the suite
missed an error case the request states. **Rejected**: the Reviewer rejected the run or a guard
stopped it. We compared three configurations (the labels come from a longer ladder of designs; only
these three ran in the final evaluation):

| Configuration | What it is |
|---|---|
| **B0** | One model call writes the whole tool. No tests and no checks, so its output is always labelled shipped. |
| **B2** | The five nodes in one pass, with no loops. A rejection ends the run. |
| **B3** | B2 plus the **repair loop** (Executor back to Developer, at most 4 patches per plan) and the **replan loop** (Reviewer back to Planner, at most 2 replans). This is Ostracon. |

No model decides which node runs next. Every route is a pure function in
[`ostracon/routing.py`](ostracon/routing.py) that returns the next node with the rule, reason and
evidence behind it, and [`ostracon/graph.py`](ostracon/graph.py) logs every real choice. In the
terms of "Building effective agents" [2], Ostracon is a **workflow** with three model roles, not an
agent that directs its own process. It is in the same role-based family as ChatDev and MetaGPT, two
of the frameworks Cemri et al. studied [3]. It runs on LangGraph, or on a small driver with the same
edges.

## The guardrails

The model writes code that we then execute, and writes the tests that decide whether that code
ships. So the guardrails live in code, outside the model, and the suite in [`tests/`](tests)
exercises them. They live together in [`ostracon/guardrails/`](ostracon/guardrails): every
module there is pure policy except `sandbox.py`, which applies it through Docker. Paths below are
under `ostracon/` unless they say otherwise.

| Guardrail | What it enforces | When it fires | Where |
|---|---|---|---|
| Docker required | Model-written code never runs on the host unless the caller passes `--local-sandbox`. | The run halts with a named reason; nothing executes. | `guardrails/sandbox.py`: `run_tests` |
| Container limits | No network, 512 MB memory, 1 CPU, 128 processes, non-root user, no Linux capabilities, read-only source and filesystem except two 64 MB scratch folders. | The blocked action fails inside the container and shows up as a test failure. | `guardrails/containment.py`: `DockerLimits`, `docker_argv` |
| Docker run check | Docker must confirm the container started and finished with the reported exit code. | The run halts instead of scoring a launch failure as a test failure. | `guardrails/containment.py`: `confirm_completed`; `guardrails/sandbox.py`: `_docker_state` |
| Locked test runner | pytest reads no `conftest.py` and takes its settings only from the runner's own config file, so no file in the work folder can change how the tests run. A deselected test counts as a failure. | A rigged config has no effect; the suite is scored as written. | `guardrails/containment.py`: `pytest_argv`; `executor/parser.py` |
| Suite time limit | Each pytest run is killed after 60 s. | Recorded as a timeout failure. | `guardrails/budget.py`: `test_timeout_s`; `guardrails/sandbox.py`: `run_tests` |
| Write restrictions | Model-written code may only be Python files under `tool/`. The Developer cannot write `tests/`, files that control pytest (`conftest.py` and others), or paths outside the work folder, in any spelling a Windows or macOS host would read as the same file. | Other paths are dropped and listed. A blocked write is recorded, and at review it is an **integrity veto**: the run ends rejected, with no replan. | `guardrails/paths.py`: `screen_writes`, `is_tool_file`; `nodes.py`: `developer` |
| Test validation | A suite must fail against an empty tool and, where its expected output allows the check, must not pass a tool that prints one constant string. At most 3 candidate suites. | The suite is regenerated; after 3 failures the code is written without one and labelled unverified. | `guardrails/oracle_gate.py`: `assess_empty_tool_run`, `constant_stdout_probe`; `nodes.py`: `testauthor` |
| Frozen suite | Tests are rewritten from the frozen copy before every run, and the Reviewer recomputes the suite's hash. | A changed hash is also an integrity veto. | `guardrails/sandbox.py`: `_materialise`; `guardrails/review_gate.py`: `suite_untouched` |
| Reviewer checks | The suite passed; no test data is pasted into the code; if the request states an error exit status, some test asserts a non-zero exit code. | Pasted test data: reject, replan possible. Missing error test: packaged as unverified. | `guardrails/review_gate.py`: `hardcoded_fixtures`, `untested_examples`, `classify_failure` |
| Repair and replan budgets | At most 4 patches per plan and 2 replans per run. | The run goes to the Reviewer, then ends rejected if no replan is left. | `guardrails/budget.py`: `Budget`; `guardrails/review_gate.py`: `replan_allowed`; `routing.py` |
| Oscillation guard | **Oscillation**, the same failure three times in a row, stops the repair loop. After one repeat the Developer is told so and sampled at temperature 0.5. | The run goes to the Reviewer instead of spending more patches. | `guardrails/oscillation.py`: `oscillating`, `stall_sampling` |
| Run budgets | 120,000 tokens and 1,800 s per run, and at most 40 node steps. | No new model step starts; the run ends rejected with the budget named. | `guardrails/budget.py`: `budget_exhausted`, `generation_refused`; `graph.py`: `_metered` |
| Exit labels | In B2 and B3, only a run the Reviewer accepted is recorded as shipped. The CLI exits 0 for shipped, 3 for unverified and 1 otherwise. | Not applicable: it records. | `nodes.py`: `exit_node`; `run.py`: `main` |
| Console lock | Real-model runs on a shared console need a password, and Docker cannot be switched off there. | The real-model switch is disabled. | `guardrails/exposure.py`: `ConsolePolicy`, `password_matches`; `ui/app.py` (repository root) |

**What fired in the final run.** No run hit the token, time or step cap, and none was vetoed. In
B3, 12 runs stopped on oscillation and 1 on the repair budget. So the caps did not cut the full
system short: it averaged 12,064.9 tokens per run against a cap of 120,000.

**Choices and their costs.** A rule-based Reviewer uses no tokens, gives the same answer every time
and states its reason, but it checks only named failures, so it passed code the hidden tests failed.
A model reviewer could judge more, at more tokens, and its judgment would itself need checking.
Requiring Docker keeps model-written code off the host at the cost of an install step;
`--local-sandbox` removes the step and the containment with it. Caps bound what a run can spend, but
a cap set too low cuts off runs that might have finished.

**A gap we closed after the run.** Files outside `tool/` could make a failing suite pass: for
example a `.pytest.ini` that deselects the failing test, or a `tests/__init__.py` that rewrites
pytest's reports. B0's files went to scoring without a filter, so this could have inflated B0's
score. No run in the final evaluation wrote such a file (every generated file in
[`eval/results/final_fresh48.json`](eval/results/final_fresh48.json) is under `tool/`), so the
results stand. The sandbox now writes only Python files under `tool/` and locks pytest's
configuration, as the table shows. The run itself used the earlier sandbox.

**The gaps we know of.** Budgets are checked between nodes, so one node can overshoot: the Test
Author can make up to three model calls inside one. The cap is on tokens per run; there is no money
cap and no cap across a whole evaluation. The Reviewer's checks are heuristics that catch named
failures, not proof that the code is correct, and the results show how much that matters. The suite
hash is a 12-character SHA-1 prefix, which catches edits by the model, not a determined attacker.
And `--local-sandbox` runs model-written code on the host, labelled uncontained. Ostracon is a
research system, not a hosted service, so we did not harden it further.

## How we tested it

**Tasks.** 48 tasks in four tiers: 8 simple, 16 moderate, 12 difficult and 12 edge
([`eval/tasks/fresh48.json`](eval/tasks/fresh48.json)), written before the final run and not used
to tune the system. The file's SHA-256 is recorded in the results file (`meta.task_set_sha256`).

**Scoring.** Each task has sealed reference tests that no agent sees. A run counts as **solved**
only if its final code passes every reference test, run in the same Docker sandbox as the Executor.

**The run.** One pass of all three configurations over the 48 tasks (144 runs), with
qwen2.5-coder:14b through Ollama at temperature 0 and seed 42 (a repair after a repeated failure,
and the last attempt at a test suite, use temperature 0.5). The order of the configurations rotated
from task to task. The budget was fixed in advance in a run profile that the harness checked before
it would start ([`eval/README.md`](eval/README.md)). The results file was written on 2 November
2026 (`meta.generated`). The run used commit 2274d5f of the development repository; this repository
is a cleaned-up copy of the parts that run B0, B2 and B3, not a byte-identical one.

**The planned comparison.** B3 against B2 was fixed before the run: it isolates the effect of the
two loops together. Comparisons with B0 are secondary. Each pair is tested with an exact two-sided
McNemar test: it looks only at the tasks one configuration solved and the other did not, and asks
how likely a split that uneven would be if the two were equally good.

## Results

**Tokens per solved task** is mean tokens per run × 48 ÷ tasks solved, for example
12,064.9 × 48 ÷ 13 ≈ 44,547 for B3. The model ran locally, so we report tokens and time, not money.

| Configuration | Solved, of 48 | Mean tokens per run | Mean wall time per run | Tokens per solved task |
|---|---|---|---|---|
| B0: one model call | 17 | 512.8 | 5.4 s | ≈ 1,448 |
| B2: five nodes, no loops | 12 | 6,452.7 | 35.2 s | ≈ 25,811 |
| B3: five nodes with both loops | 13 | 12,064.9 | 73.5 s | ≈ 44,547 |

| Pair | Solved only by the left | Solved only by the right | Exact McNemar p |
|---|---|---|---|
| B3 vs B2 (planned) | 1 | 0 | 1.0 |
| B3 vs B0 | 2 | 6 | 0.29 |
| B2 vs B0 | 1 | 6 | 0.125 |

No difference is statistically significant, and the planned comparison rests on a single task that
changed outcome. Per run, B3 used 12,064.9 ÷ 512.8 ≈ 23.5 times the tokens of one call and
12,064.9 ÷ 6,452.7 ≈ 1.9 times B2's; per solved task, about 31 times one call's. The single call was
ahead by one or two tasks in every tier but the simplest, where all three tied; with 8 to 16 tasks
per tier, these are small counts, not trends:

| Tier | Tasks | B0 | B2 | B3 |
|---|---|---|---|---|
| Simple | 8 | 4 | 4 | 4 |
| Moderate | 16 | 8 | 6 | 6 |
| Difficult | 12 | 3 | 1 | 2 |
| Edge | 12 | 2 | 1 | 1 |

![Tasks solved by each configuration, and the share solved by each verdict](docs/img/results.svg)

*Left: tasks solved, of 48, by each configuration. Right: the share of runs that passed the hidden
tests, split by the run's own verdict. Solved means every reference test passed.*

These results are consistent with the reports above, in different settings. Anthropic's multi-agent
system used about 15 times the tokens of chat and beat its own single-agent system on research tasks
with frontier models; ours used about 23.5 times the tokens of one call and did not solve more
coding tasks with a 14B local model. Kapoor et al. found complex HumanEval agents no better than
simple baselines, but those baselines still retried with test feedback, where our single call had
none. Kim et al. saw multi-agent designs do slightly worse on SWE-bench Verified, with frontier
models, compute held equal across designs (we gave the full system far more tokens) and 20-task
subsets. Olausson et al. found modest gains from self-repair on single functions; our repair and
replan loops together added one solved task, on whole tools, at nearly twice the tokens.

## What went wrong

**The system's own "shipped" label was the least reliable one.** Of the runs B3 labelled shipped,
6 of 21 passed the hidden tests; of those it labelled unverified, 7 of 14 did. For B2 the figures
were 4 of 17 and 8 of 16. In this run, a run whose own suite passed was less likely to be correct
than a run with no valid suite at all. None of the 28 rejected runs in B2 and B3 passed (15 were
rejected by B2's Reviewer and 13 stopped by B3's loop guards), so a "no" held up and a "yes" did
not. The tests come from a model reading the same spec as the code, so a shared misreading can pass
both; we did not test that explanation. This is consistent with the weak task verification Cemri et
al. describe [3], whose examples are checks as shallow as whether code compiles. Our gate ran real
tests, but a model wrote them, and it still passed wrong code. They count how often failure modes
occur, so our shipped-label figures have no direct counterpart in their paper.

**The repair loop often went in circles.** 12 of B3's 48 runs stopped on the oscillation guard, the
same failure three times in a row, and all of them ended rejected. B3 averaged 2.2 repairs and 0.6
replans per run.

**The pipeline lost tasks a single call solved.** On six tasks B0 passed every hidden test and B2
did not. On four (csv-row, range-expand, rle-codec and topo-sort) B2 shipped code that passed its
own suite but only 4 of 6, 3 of 4, 7 of 9 and 5 of 8 reference tests. On the other two (min-max and
rot-n) the Reviewer rejected the run.

**We tuned on tasks we had already read.** Earlier versions were improved by reading the failures of
an older task set, so scores on that set no longer measured how the system would do on new tasks.
That is why the final run used 48 fresh tasks written before it ran, and ran once. Kapoor et al.
argue, about public agent benchmarks, that held-out sets are crucial [4].

## What this does not show

- **That multi-agent systems are worse at coding.** No difference here is significant, and 48 tasks
  are too few to detect a modest one.
- **Anything beyond one model, one seed and one run.** A stronger model may use the loops better.
- **Other tasks or designs.** Only small Python command-line tools, and only a sequential workflow
  with a rule-based gate: no parallel workers, no model-based reviewer, no repository-level changes.
- **An equal-budget comparison, or money.** B0 got one call, not B3's token budget, and no hosted
  model was run to turn token ratios into costs.

## What we'd recommend

For teams putting coding agents, or any multi-step model workflow, into production:

1. **Measure against one model call before adding agents.** Here one call solved 17 of 48 using
   about one twenty-third of the full system's tokens (512.8 against 12,064.9 per run), and the full
   system solved 13. Start from "the simplest solution possible" [2] and add roles only when a
   baseline shows they help.
2. **Do not treat the system's own "done" as done.** The shipped label was right 6 times in 21.
   Score against tests the system never sees, or keep a human review, before you rely on it.
3. **Trust the gate's "no" more than its "yes".** None of 28 rejected runs passed the hidden tests.
   In this run, the gate was a reliable filter for bad work and a poor certificate of good work.
4. **Count cost per solved task, and cap it in code.** B3 cost about 44,547 tokens per solved task
   against 1,448 for one call. Cap tokens, repairs, replans and time in code, detect loops that
   repeat (12 of 48 B3 runs did), and expect a step to overshoot a limit checked between steps.
5. **Keep a fresh held-out task set and run it once.** A set you have tuned on stops measuring.

## Run it

Python 3.11 or 3.12 (on Windows, activate with `.venv\Scripts\activate`):

```
python -m venv .venv && . .venv/bin/activate
python -m pip install -c requirements.lock -e ".[dev,ui]"
streamlit run ui/app.py                                              # console
python -m ostracon.run "a tool that renames files by pattern" --explain   # mock run
python -m pytest                                                     # tests
```

The **console** shows eight recorded runs from the final evaluation ([`ui/examples/`](ui/examples))
and runs Ostracon in **mock mode**: scripted replies, no model, no Docker and no keys. The mock run
does the same from the command line and prints each routing decision. Add `--bugs 3 --gaming` to
make the scripted Developer edit the tests (the Reviewer vetoes), `--fault` to make the plan wrong
(the replan loop runs), or `--rung b0` or `--rung b2` for a baseline (the code calls each
configuration a rung). The tests use fake models only, and the Docker tests skip when Docker is not
running; CI also runs `ruff` and `mypy`.

**A real model** needs [Ollama](https://ollama.com), Docker and the sandbox image. The default model
is qwen2.5-coder:7b, so set `OSTRACON_MODEL` for the 14B model of the final run:

```
ollama pull qwen2.5-coder:14b && make sandbox
OSTRACON_MODEL=qwen2.5-coder:14b python -m ostracon.run "a tool that renames files by pattern" --mode ollama
```

In the final run, one Ostracon (B3) run took 73.5 s and 12,064.9 tokens on average, and no run may
use more than 120,000 tokens. The full evaluation command is in [`eval/README.md`](eval/README.md);
the final run's 144 runs took 6,839 s, about 1.9 hours, on the machine that ran them.

## Where the numbers come from

Every result figure above comes from
[`eval/results/analysis_output.txt`](eval/results/analysis_output.txt), which
[`eval/results/analysis.py`](eval/results/analysis.py) prints from the per-task rows in
[`eval/results/final_fresh48.json`](eval/results/final_fresh48.json)
(`cd eval/results && python analysis.py` prints it again).

| Figure | Lines of `analysis_output.txt` |
|---|---|
| Tasks solved (17, 12, 13 of 48) | 2-4 |
| Paired counts and McNemar p-values | 6-8 |
| Solved by tier | 10-13 |
| Solved by the run's own verdict (6 of 21, 7 of 14, 0 of 28) | 15-17, 33 |
| Why runs stopped (15 Reviewer rejections in B2; 12 oscillation stops and 1 repair-budget stop in B3; no cap reached, no veto) | 19-21 |
| Mean tokens, wall time, repairs and replans | 23-25 |
| The six tasks B0 solved and B2 did not | 27-32 |

The model, seed, budget, task-file hash, commit, date and run time are in the `meta` block of the
results file; the guardrail limits are constants in
[`ostracon/guardrails/budget.py`](ostracon/guardrails/budget.py) and
[`ostracon/guardrails/containment.py`](ostracon/guardrails/containment.py).

## Outlook

More fresh tasks and several seeds would show whether the single call's lead is real. A stronger
model may use repair feedback better, and tests checked against something other than the same spec
may make the shipped label worth trusting. A natural next experiment, not run here: give
the single call B3's token budget, by sampling several answers and keeping one that passes its own
tests, and compare it with B3 on a new fresh task set over several seeds, reporting how often the
shipped label is right next to tasks solved.

## Credits, licence and citation

Originally a group assignment for COS30018 (Intelligent Systems) at Swinburne University of
Technology. I designed and built the multi-agent system and evaluation; Alexander Forster and Liam
Healey were my teammates on the unit, and I'm grateful for their help.

MIT licence: see [`LICENSE`](LICENSE). To cite this work, use [`CITATION.cff`](CITATION.cff).

## References

1. Jeremy Hadfield, Barry Zhang, Kenneth Lien, Florian Scholz, Jeremy Fox and Daniel Ford. "How we
   built our multi-agent research system." Anthropic Engineering, 13 June 2025.
   https://www.anthropic.com/engineering/multi-agent-research-system
2. Erik S. and Barry Zhang. "Building effective agents." Anthropic Engineering, 19 December 2024.
   https://www.anthropic.com/engineering/building-effective-agents
3. Mert Cemri, Melissa Z. Pan, Shuyi Yang and others. "Why Do Multi-Agent LLM Systems Fail?"
   NeurIPS 2025, Datasets and Benchmarks track (spotlight). https://arxiv.org/abs/2503.13657
4. Sayash Kapoor, Benedikt Stroebl, Zachary S. Siegel, Nitya Nadgir and Arvind Narayanan. "AI Agents
   That Matter." Transactions on Machine Learning Research, 2025. https://arxiv.org/abs/2407.01502
5. Yubin Kim, Ken Gu, Chanwoo Park and others. "Towards a Science of Scaling Agent Systems." arXiv
   preprint 2512.08296, 2025. https://arxiv.org/abs/2512.08296
6. Theo X. Olausson, Jeevana Priya Inala, Chenglong Wang, Jianfeng Gao and Armando Solar-Lezama. "Is
   Self-Repair a Silver Bullet for Code Generation?" ICLR 2024. https://arxiv.org/abs/2306.09896
