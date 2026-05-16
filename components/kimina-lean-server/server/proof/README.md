# OProver proof verifier entrypoints

This directory intentionally keeps only the verifier pieces used by the OProver inference feedback loop.

## Files

- `lean_proof_v2.py`: validation client used by `components/inference/run_tp_feedback.py`. It reads inference JSONL, sends proofs to a running Kimina Lean Server `/api/check` API, and writes verification JSONL.
- `start_servers.sh`: feedback-loop server launcher used by `components/inference/run_tp_feedback.sh`. It starts one Kimina Lean Server process in the foreground so the caller can own and clean up the PID.

## Public local server startup

For standalone verifier serving, prefer the component-root entrypoint:

```sh
cd components/kimina-lean-server
./run_local_server.sh
```

or:

```sh
uv run python -m server
```

`run_local_server.sh` uses port `8000` by default. The feedback loop uses `start_servers.sh` with `OPROVER_LEAN_SERVER_PORT` defaulting to `8002`.

## Feedback-loop usage

The inference feedback script starts the verifier automatically:

```sh
cd components/inference
bash run_tp_feedback.sh
```

Internally it launches:

```sh
cd components/kimina-lean-server/server/proof
bash start_servers.sh "01" "${OPROVER_LEAN_SERVER_PORT:-8002}"
```

Then `run_tp_feedback.py` calls:

```sh
python components/kimina-lean-server/server/proof/lean_proof_v2.py \
  --input_file <generated-jsonl> \
  --output_file <verified-jsonl>
```

## Required paths

Both server entrypoints expect a built Lean project and REPL binary:

- `LEAN_SERVER_PROJECT_DIR`: defaults to `components/kimina-lean-server/mathlib4`.
- `LEAN_SERVER_REPL_PATH`: defaults to `components/kimina-lean-server/repl/.lake/build/bin/repl`.

Run `bash setup.sh` from `components/kimina-lean-server` to build the default local layout, or set those variables to existing external paths.
