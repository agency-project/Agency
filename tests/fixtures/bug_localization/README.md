# Data needed for the integration test

Frozen recordings of `django__django-11066`, one per registered harness. Used by
`tests/integration/test_replay_real_recording.py`, which replays every harness on every sandbox
and fails for a harness with no recording.

`native`, `claude_code` and `codex` were frozen from
[bug_localization](https://github.com/agency-project/agency-benchmarks/tree/main/targeted/bug_localization)'s
own output. Every other harness is recorded by `record_recording.py` in this directory, which runs
the test's own skill against the same image with a live LLM:

```bash
python tests/fixtures/bug_localization/record_recording.py <harness>
```

When a harness is registered, run that for it and commit the two files it writes.

## When to refresh

- Agency's own transcript format changes,
- a harness pin changes (the recording must be replayed with the same harness
  version that made it -- see *Version stamps* below), or
- you want a different recorded conversation.

Older recordings (pre `message_block_lookup`) carry their block payloads in
a `blocks` table. The reader joins `exchange_chain` against
`message_block_lookup`, so refresh such a recording in place with:

```bash
python3 - <<'EOF'
import sqlite3

db = sqlite3.connect("recording.sqlite3")
db.execute("CREATE TABLE message_block_lookup (hash TEXT PRIMARY KEY, payload TEXT NOT NULL)")
db.executemany(
    "INSERT OR IGNORE INTO message_block_lookup VALUES (?, ?)",
    db.execute("SELECT hash, payload FROM blocks").fetchall(),
)
db.commit()
```

## Steps

- Set where your `agency` checkout is (used in step 2):
  ```bash
  AGENCY_DIR=~/agency
  ```

- **1. Record a run for each harness**, in your `agency-benchmarks` checkout:
  ```bash
  cd targeted/bug_localization
  for h in native claude_code codex; do
    python benchmark.py --harness "$h" --instance django__django-11066   # add --base-url/--model if needed
  done
  ```

  The benchmarks suite pins its own (older) Agency API; if its `benchmark.py`
  no longer runs against a current Agency checkout, an equivalent recording is
  just one real `Agent.run` of the test's own `_bug_localizer_skill()` against
  the instance's SWE-bench image (`agency-bench/bug-localization-py312:<id>`,
  Python 3.11+ -- the daemon needs `tomllib`) with a live LLM, followed by
  step 2 below.

- **2. Freeze each run's db and copy `result.json`** — run this from the same directory:
  ```bash
  python3 - "$AGENCY_DIR" <<'EOF'
  import sqlite3, shutil, sys
  from pathlib import Path

  DEST = Path(sys.argv[1]) / "tests" / "fixtures" / "bug_localization"

  for harness in ("native", "claude_code", "codex"):
      src_dir = next(Path("output").glob(f"{harness}/*/django__django-11066"))
      src_db = next((src_dir / "agent_logs").glob("agent_*_data.sqlite3"))
      dest_dir = DEST / harness
      dest_dir.mkdir(parents=True, exist_ok=True)
      dest_db = dest_dir / "recording.sqlite3"
      dest_db.unlink(missing_ok=True)

      conn = sqlite3.connect(str(src_db))
      conn.execute(f"VACUUM INTO {str(dest_db)!r}")  # not a plain copy -- see note below
      conn.close()

      shutil.copy(src_dir / "result.json", dest_dir / "result.json")
      print(harness, "->", dest_db)
  EOF
  ```

- **3. Confirm it still passes:**
  ```bash
  cd "$AGENCY_DIR" && pytest tests/integration/test_replay_real_recording.py -v
  ```

## Version stamps

Every `agent_created` event carries a `provenance` record (agency version and
commit, Python version, and the harness binary's self-reported `--version`
output). `test_replay_real_recording.py` compares the recording's harness
version against the installed pin and **warns** on mismatch or on a missing
stamp (pre-stamping recordings have none). Treat that warning as "re-record
soon": positional replay can misalign across harness versions, because a new
version can send a model request the recording never saw.

## Requests a harness adapter answers itself

Replay hands the Nth recorded answer to the Nth model request, so a recording
must hold only requests that reach the model. The claude_code, codex, grok and
antigravity adapters answer their CLI's session-title request themselves, and
opencode's title generation is turned off; grok's dashboard lines and
antigravity's tool-safety reviews are answered by their adapters too. The `codex`
recording was made while codex's title request still reached the model; that one
exchange was removed from it, leaving the conversation's seven.

## Why `VACUUM INTO`

A plain file copy can miss most of the conversation. For example, fresh writes sit in an uncheckpointed
`-wal` file next to the main `.sqlite3` file, not in the file itself. `VACUUM INTO` opens
the db normally first, which merges that in, then writes one clean, complete file.

## Note

The test's expected answer comes straight from the `result.json` you drop in each
harness's folder.
