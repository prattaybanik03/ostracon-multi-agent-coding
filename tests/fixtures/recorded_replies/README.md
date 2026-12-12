Real model replies, kept as they were written.

- `*_candidate2.txt` and `gate_line-count_first.txt`: Test Author replies that crashed with
  `NameError: name 'os' is not defined` on the empty-tool check, before any assertion ran. The
  model had copied the helper's `run` function but not the imports above it.
  `tests/test_suite_replay.py` replays them through `normalise_suite` and the real gate.
- `chat_*.txt`: replies written like a chat assistant (prose and a fenced code block per file)
  instead of `<<<FILE>>>` blocks. `tests/test_markdown_replies.py` checks that the file parser
  reads them.
