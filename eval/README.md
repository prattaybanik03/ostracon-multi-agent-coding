# Evaluation

| Path | What it is |
|---|---|
| `harness.py` | Runs each configuration (B0, B2, B3) on each task, then scores the code it produced against the task's sealed reference tests, which no agent sees. Writes a journal while it runs (`--resume` continues it) and a results file at the end. |
| `journal_lock.py` | Stops two harness processes from writing the same journal. |
| `tasks/fresh48.json` | The 48 held-out tasks of the final run: id, tier, prompt and sealed reference tests (8 simple, 16 moderate, 12 difficult, 12 edge). |
| `results/final_fresh48.json` | The final run: one row per task and configuration (144 rows), with the trace, routing decisions, generated code and sealed-test score of each run. |
| `results/analysis.py` | Prints the descriptive tables of the final run from `final_fresh48.json`. |
| `results/analysis_output.txt` | Its saved output, the source of every result figure in the top-level README. The run settings that README quotes (model, seed, budget, task-file hash, commit, run time) come from `meta` in `final_fresh48.json`. |

`tasks/fresh48.json` is byte for byte the task file the final run used: its SHA-256,
`80044c909b01bdaabbdfac1553227a4ed8d8d50682e7f43afe3f1fd2769bce3d`, is `meta.task_set_sha256` in
the results file, which names it by its earlier path, `eval/heldout_fresh/tasks.json`.

In `final_fresh48.json`, one field was changed after the run: `meta.ostracon_path`, a local folder
on the machine that ran it, now reads `<run-machine>/ostracon`.

`meta.run_identity.final_profile` and `final_profile_seed` record that the final run used a fixed
run profile: the harness refused to start unless the model, its digest, the Ollama version, the
sandbox image and the budget matched the values recorded in `run_identity`. The harness here has
the same budget defaults but not that switch (`--expect-digest` and `--expect-ollama-version`
still check the model).

## Commands

```
# check the harness: 48 tasks, B3, mock replies, no model, no Docker (measures nothing)
python -m eval.harness --tasks eval/tasks/fresh48.json --rungs b3 --mode mock --allow-mock \
    --local-sandbox --out results/smoke

# a real run of the three configurations: needs Ollama, Docker and the sandbox image (make sandbox)
python -m eval.harness --tasks eval/tasks/fresh48.json --rungs b0 b2 b3 --order balanced \
    --mode ollama --out results/fresh48

# re-print the final run's tables
cd eval/results && python analysis.py
```
