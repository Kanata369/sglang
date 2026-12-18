# FA3 ragged verify probe

This manual experiment investigates SGLang [#57651](https://github.com/sgl-project/sglang/pull/57651) at base `99092dd9cb`. Checking out this branch leaves the runtime unchanged. The scripts include a standalone FA3 reproducer and optional source instrumentation for a dedicated DSpark test server.

## One GPU, no weights

In an SGLang environment with FA3 installed, run from the repository root.

```sh
PROBE="$PWD/test/manual/kernels/fa3_ragged_probe"
python "$PROBE/repro.py"
```

The reproducer simulates one TP2 rank with BF16 inputs, 16 Q heads, one KV head and head dimension 128. It deliberately tests an invalid caller configuration. Padding `[4,4,7,8]` to `[4,4,7,9]` exceeds `max_seqlen_q=8`. On H200 with an 8192-column page table and automatic splitting, 1792 live output elements retained their prefill values. The last eight live rows accounted for `[128,128,256,256,256,256,256,256]`. Keeping length 8 or forcing one split produced zero misses. The positive assertion can fail when the backend picks a different schedule. A 512-column page table did not reproduce this result.

## Instrument a test checkout

Use an editable installation pointing at this checkout. Stop the server before applying or removing the patch. Keep HEAD and the scripts unchanged until removal. `instrument.py` generates a patch against HEAD and uses `git apply` to edit the DSpark and FlashAttention call sites and install `cause_probe.py` under `python/sglang/srt`.

```sh
python "$PROBE/instrument.py" check
python "$PROBE/instrument.py" apply
git diff --stat
```

Run the server in a fresh private directory outside the repository. Use only synthetic test requests. Traces include token IDs, logits summaries and cache locations. Tensor snapshots include pre-call buffer contents. Keep those files local. The probe changes allocation and timing even without a control file, so exclude these runs from performance measurements.

The model experiment used MiniCPM5-15B-A2.5B and its DSpark draft, BF16, two H200s, page size 1, no radix cache, a single target graph per tier and four requests per batch. Use a pinned DSpark planner table if comparing different launches. The caller supplies weights, prompts and the table. Exact lengths depend on these inputs.

```sh
SGLANG_RAGGED_VERIFY_MODE=compact python -m sglang.launch_server \
  --model-path "$TARGET" --speculative-draft-model-path "$DRAFT" \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 7 \
  --speculative-dspark-sps-table-path "$TABLE" --tp-size 2 \
  --dtype bfloat16 --attention-backend fa3 --moe-runner-backend triton \
  --context-length 8192 --cuda-graph-max-bs-decode 4 \
  --cuda-graph-backend-prefill disabled --disable-radix-cache
```

## Capture and replay

Use a second shell in the server working directory. Set `PROBE` to the absolute path above. Run one isolated batch at a time. Before each batch, replace `control.json` with one JSON object from the examples below. Wait for the batch to finish before changing the file. Remove it to stop recording.

Start with `{"tag":"survey"}`. Inspect `trace0.jsonl` for a graph step with four live requests, `lens` summing to less than `tier` and a last Q length (`cu[4] - cu[3]`) above `m`. The trigger `at` is the last request's prefix length. Substitute your value for 297 throughout. Use unique tags and a prefix reached only once per batch.

```json
{"tag":"baseline","at":297,"save":true}
```
```json
{"tag":"pos","at":297,"fill":19,"save":true}
```
```json
{"tag":"neg","at":297,"fill":-23,"save":true}
```

`before` snapshots the original output and uses a persistent GPU mask to select prefill elements inside the captured graph. `after` verifies the output pointer and snapshots the returned tensor. DSpark `begin` and `end` run outside replay to set controls and collect results. Compare the same incoming step, since changing the prefill can change later generation.

```sh
python "$PROBE/masks.py" 0 297
python "$PROBE/masks.py" 1 297
```

The paired snapshots must match in geometry and packed input IDs. The resulting masks exclude padding. For a second run with matching live inputs, use the saved pre-call values from `baseline` only at missed coordinates. Repeat with `control` to change only the complementary live coordinates. Use `field` set to `post` to substitute computed outputs from an aligned reference run. Keep the same rank mapping, contiguous layer IDs starting at zero and tensor shapes. Regenerate masks for each step.

```json
{"tag":"swap","at":297,"load":"baseline","field":"pre","mask":"live"}
```

For an optional KV control, `{"tag":"zeroV","at":297,"kind":"v"}` temporarily zeros candidate V slots outside active prefixes and the verify write set. `k` and `kv` select the other controls. Use a dedicated process without unrelated requests. Restart after any exception during intervention. Check `writes` and `actual` in the trace before interpreting a result.

Stop the server and run `python "$PROBE/instrument.py" remove` to reverse the patch. Verify with `git status --short`.
