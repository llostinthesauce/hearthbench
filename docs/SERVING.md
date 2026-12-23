# Serving, in plain language

This is the map of how local inference works here: what lives where,
how to start and stop it, and what each knob actually does. Every claim here is
either verifiable by running the command shown or came out of a measurement in
this repository — not from vendor documentation.

If you read one thing: **this folder is the one place models get served from.
Everything else borrows.**

---

## 1. The map

```
hearthbench/                <-- the one core place
├── .venv/                  the Python that serves models (patched, see §6)
├── scripts/serve_local.sh  the only thing that starts a server
├── configs/
│   ├── model_catalog.json  committed: which models exist, and their settings
│   ├── models.local.json   generated: what is actually on this disk
│   └── local.toml          machine paths and endpoints
└── llm.py                  the commands you type
```

Clients can connect to a running server or launch a specific model.

| Who | How it borrows | Cares which model is loaded? |
| --- | --- | --- |
| Any OpenAI-compatible client (opencode, scripts) | points at `127.0.0.1:8080` / `:8085` | No. Uses whatever is loaded |
| Pi | `llm pi sync --apply` aligns the direct endpoints and the authenticated oMLX profiles | Generic profiles follow the port. oMLX profiles send the selected alias |
| `scripts/qwen_helper.py` | resolves the configured stock Qwen family, or `qwen27` without a setting | Yes. Checks the exact artifact before sending a task |
| On-demand client | calls `scripts/serve_local.sh` with a model selector | Yes |

Pointing at a **port**, not a model, is the good pattern: you change what is
loaded and the clients follow, with no config edit. `serving.default_qwen` in
`configs/local.toml` sets the helper's model.

An on-demand client can pass the chosen model and `--fatal-worker` to the same
launcher. Pass `--ctx` only when the caller has configured a context override.
`llm doctor` can check such a client: give it a `route_command` in
`configs/local.toml` (see `configs/local.example.toml`).

**Nothing here is "global."** The only machine-level pieces are three one-line
wrappers in `~/.local/bin` (`llm`, `local-ai`, `llama-serve`) and Homebrew's
`llama-server` binary for the direct runtimes. Their model registry uses
`~/.lmstudio/models`. The bundled oMLX runtime uses its dedicated
`~/.omlx/models` catalog.

### The ports

| Port | What | Started by |
| --- | --- | --- |
| 8080 | llama.cpp (GGUF files) | the launcher |
| 8085 | MLX (model directories) | the launcher |
| 1234 | LM Studio | the LM Studio app — not ours, `stop --all` leaves it alone |
| 18333 | oMLX, authenticated on loopback | `llm serve --backend omlx` |

---

## 2. Starting and stopping

```bash
llm help                        # command reference (also: llm help serve)
llm status                      # what is running, and which model
llm serve                       # configured daily oMLX model, or the picker without one
llm serve --pick                # direct model picker
llm serve qwen4                 # stock Qwen4 GGUF on 8080
llm serve qwen27                # preferred stock Qwen3.8 variant
llm serve --backend omlx        # start the oMLX catalog service
llm use qwen27 --port 8085      # switch the loaded model (stop, then serve)
llm restart                     # restart the configured daily service
llm stop --port 18333           # stop the daily catalog
llm stop --port 8085            # stop one
llm stop --all                  # stop everything we started
llm bench                       # the benchmark TUI
llm web                         # browser control surface
llm doctor                      # is anything broken
```

`llama-serve` is the same system: it now forwards to `llm serve`, so old muscle
memory keeps working and there is only one place on the machine that knows where
this checkout lives. `local-ai` is the same command as `llm`.

All three are installed by `llm shortcuts sync --apply` into `~/.local/bin`. If
you move this repository, run that once and every command follows.

Two things worth knowing:

- **A listening port is not readiness.** `/v1/models` answers while weights are
  still loading. `llm status` shows `loading` for that state and `serving` once
  the server answers. Only a real completion proves it can generate.
- For direct MLX and llama.cpp, `llm status` identifies the model from the
  process arguments. For oMLX, it reports the number of loaded models from
  `/health` without triggering a load. An idle oMLX catalog can accept requests.

**Restart after interrupting a generation.** A server that served an aborted
request was measured at ~2.8 prompt tokens/sec against 414–473 on a fresh one.
Observed once and confounded by leftover swap, so it is not proven — but
`llm restart` is cheap.

### oMLX and Pi

oMLX is optional. Set `[serving.omlx].default_model = "muse15"` in `configs/local.toml`,
run `llm serve` in one terminal, then `pi` in another. The launcher checks
that the alias maps to the sole default, has complete weights and locks xhigh.
If the alias is absent from local.toml, bare serve opens the direct picker.
To select the daily route explicitly, run

```bash
PI_OFFLINE=1 pi --model omlx/muse15 --thinking xhigh
```

The launcher calls the bundled CLI from oMLX 0.8.7. It serves the configured
catalog, so choose the model in the client. `llm restart --backend omlx` and
`llm stop --port 18333` manage the service. The launcher applies port overrides
for that process. `~/.omlx/model_settings.json` controls the model context,
Lightning MTP, and SSD N-gram offload. `~/.omlx/settings.json` owns auth and the
memory guard. The tested profile leaves Muse unpinned with a 30-minute idle timeout.
`llm pi sync --apply` sets xhigh as the only thinking level on the configured
Muse and Qwen4 oMLX models. The generic direct profiles still follow the model on their
port. When they use Qwen4, the local server enforces xhigh.

For NemoChonk, use `/model` in Pi and choose `omlx/nemochonk`, or run
`pi --offline --model omlx/nemochonk --thinking max`. Local profiles pin the highest
supported level. NemoChonk uses Max, Muse 1.5 and both Qwens use XHigh. Selecting
a model in the oMLX app does not change the model ID Pi requests. Choose
`omlx/qwen4-35b-oq6e` for Qwen4. Switching models on a 64 GiB Mac
can evict the other model, so avoid simultaneous heavy requests.
If oMLX reports HTTP 507, check memory pressure and close unused applications
before retrying. Neither model requires a permanent wired memory override
for the short prompts tested here.

The tested Muse profile allows **262,144 total tokens**, including up to **32,768
generated tokens** for thinking and the answer. Budget at most 229,376 tokens
for input, including templates, history and tool definitions, to leave the full
output allowance. Pi can reduce output as context grows. Check the profile with
`llm models inspect muse15`.

On December 20, the 64 GiB Mac recovered six values across 229,362 input
tokens. The growing ledger reused 120,832 cached tokens at that step and
still took 460 seconds to start generating. Cold 98,280-token input took
307 seconds to first token. Prefer smaller working sets and stable prefixes
for interactive edits. This tests retrieval with short answers. Long project
reasoning and a full 32K generation are separate workloads.

The [Meta DFlash assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c)
is separate from the target weights. oMLX quantizes it to 4 bits at load.
The shared service allows one request at a time and uses a 6 GB RAM-only
prompt cache. oMLX manages vision features separately and may store them
locally on disk. Keep the prefill guard on. For Pi image support see
[Muse model notes](MODEL_NOTES.md#muse-glimmer-15-30b).

**Qwen4 alternative.** Its limits remain 196,608 context and 65,536
generated tokens. Check them with `llm models inspect qwen4 --backend omlx`.

On December 12, the 64 GiB machine recovered three codes near the start,
middle and end of a 193,976-token input in 102 seconds through oMLX. Available
memory fell to about 5 GiB. A 252,014-token attempt returned no usable
completion. The exact cause was unresolved. Both probes used an experimental
262,144 allocation. The Qwen4 setting leaves margin below the failed attempt.
GGUF recovered the same codes at 191,037 input tokens in 218 seconds with
about 19 GiB still available. These are short-answer retrieval tests. They
do not establish reliable reasoning at every position or a full 65,536-token
generation. Launch one model at a time for long contexts.

---

## 3. Two backends, two shapes on disk

| | llama.cpp | MLX |
| --- | --- | --- |
| On disk | one `.gguf` file | a directory with `config.json` + `.safetensors` |
| Server | `llama-server` | `mlx_lm.server` or `mlx_vlm.server` |
| Port here | 8080 | 8085 |
| Speed (27B) | ~13 tok/s at Q5_K_M | ~17 tok/s at oQ4 |
| RAM / heat | 46–48 GB, 85–87 °C | ~61 GB, 90–95 °C |

MLX is faster and more energy-efficient on this machine; llama.cpp is cooler,
leaner on RAM, and the fallback when MLX cannot load something.

`model_type` in a model's `config.json` decides which MLX server can serve it.
`mlx_lm` handles ordinary text models. Some architectures it simply cannot load
(`gemma4_unified`, `muse_glimmer`), so the launcher reads `config.json` and
routes those to `mlx_vlm` automatically — you do not pass a flag for it.

**A quant label is not a specification.** Two publishers' `Q4_K_M` of the same
model measured 0.984 and 0.938; the second failed an agent task 3/3 and dropped
to 0.833 on instruction following. Same model, same nominal precision, same
serving path. The registry therefore distinguishes variants by **path**, never
by quant label.

---

## 4. The knobs

### Context: model capacity, allocation, and tested workloads

Ordinary llama.cpp chat launches use the model's native window (`-c 0`) and
one slot unless the family has a local allocation. Qwen4 GGUF is set to
262,144. MLX grows its cache dynamically. The old 65,536 catalog
value is no longer a default serving ceiling. `llm serve MODEL --ctx N` makes
an explicit allocation choice for llama.cpp; on MLX the launcher reports that
this flag does not enforce a cache limit.

A declared 262,144-token window is architecture metadata, not a promise that
this machine can prefill that many tokens with every backend, quantization,
image count and KV format. Earlier 131K MLX trials exhausted Metal memory;
that evidence remains relevant, but it is not a universal model limit. Model
policy keeps declared context separate from recommended and verified workloads.
It does not silently apply RoPE/YaRN extensions beyond native context.

Pi's direct MLX client has a 65,536-token budget. Its generic GGUF profile
uses the smaller of 262,144 and the smallest installed GGUF's configured
allocation. LM Studio manages its own server settings. `llm pi sync` previews changes.
`llm pi sync --apply` backs up
and merges them without replacing other providers. `llm doctor` checks drift.

### KV cache: two different knobs with similar names

The KV cache stores the attention Keys and Values of tokens already processed
so they are not recomputed. It is usually the thing that runs you out of memory.

| Flag | Where | What |
| --- | --- | --- |
| `-ctk` / `-ctv` | llama.cpp | the **data type** of the cache (`f16`, `q8_0`, …) |
| `--kv-bits`, `--kv-quant-scheme` | launcher routes to `mlx_vlm` | **quantizing** the cache |

These are not the same knob and they are not interchangeable.

Two traps:

- **llama.cpp's default here is already quantized.** `serve_local.sh` passes
  `-ctk q8_0 -ctv q8_0`. A genuine "unquantized KV" llama.cpp baseline needs an
  explicit `--kv-type f16`.
- **The launcher still routes KV experiments to `mlx_vlm`.** MLX-LM 0.32.0
  now offers native KV quantization, but that path is not enabled here. Asking for KV quantization
  switches you to `mlx_vlm.server`. The core supplies omitted sampling settings
  through request middleware on that backend. Use an `mlx_vlm --kv-bits 0`
  control arm to isolate cache changes from the backend switch.

Also model-specific: Qwen3.8-27B is `model_type qwen3_5`, a hybrid attention
design with `full_attention_interval = 4`, so **only 16 of its 64 layers hold a
KV cache at all**. KV sizing intuitions from an all-full-attention model do not
transfer. Measure.

### Sampling

The authoritative resolver is `scripts/model_policy.py`. It combines installed
model metadata with `configs/model_catalog.json`, including separate thinking
and nonthinking recipes. Do not copy one Qwen recipe into every client/model.
For example, current Qwen nonthinking uses temperature 0.7, top-p 0.8, presence
penalty 1.5 and repetition penalty 1.0; Gemma uses different values.

The launcher applies defaults to llama.cpp and patched mlx-lm. The core's
`mlx_vlm_server.py` middleware applies them per request for mlx-vlm and maps
Pi's `default_model` alias to the model chosen at startup. Explicit request
samplers remain overrides. Pi's managed local profiles omit sampler fields.

Changing core policy affects new launches (and live policy reads); restart an
already running server to pick up launch-time defaults. Pi provider/endpoints
need `llm pi sync --apply` after those definitions change. No background updater
silently changes runtimes.

### Thinking and reasoning effort

**Qwen4 always uses `xhigh`.** Its native default is `high`. For local chat
and benchmarks, the core sets `enable_thinking=true` and `reasoning_effort=xhigh`.
Those settings take priority over launch flags, saved chat choices and client
requests, including `--no-thinking`.

llama.cpp accepts per-request overrides of both startup flags. To enforce
the lock, the launcher reads the GGUF's embedded template, prepends the two
required inputs and caches that copy by content hash for `--chat-template-file`.
The original weights and template stay on disk as supplied. On oMLX the local
model settings pin both keys with `forced_ct_kwargs`.

**Stock Qwen3.8-27B** also runs at `xhigh`. Monitor
long generations and preserve timeout and format errors separately. In an earlier exact-word-count test this model
looped for 28,598 reasoning characters at `xhigh`. On the same prompt `low`
and `medium` exhausted a 512-token answer budget before reaching content.

`reasoning_content` carries prior turns' thinking in the conversation
history. See §6 for the multi-turn tool handling.

A response that terminates is not proof of instruction compliance. Exact-count
and format misses are a different failure from a serving loop; report them
separately.

### MTP (speculative decoding)

A small "draft" head proposes several tokens and the big model verifies them in
one pass. Two on-disk shapes, both auto-detected: an embedded head
(Qwen3.6-35B-A3B-MTP) and a separate draft file (Gemma 4's `mtp-*.gguf`).
llama.cpp cannot combine it with `--mmproj` or `-np > 1`, so MTP mode forces
`-np 1` and drops mmproj. Turn it off with `--no-mtp`.

For Qwen MTP, use `mlx_vlm`: `mlx_lm` 0.32.0 has generic draft-model support
but still has no `qwen3_5_mtp` implementation.

---

## 5. Which model to use

`llm serve qwen27` selects the preferred stock Qwen3.8 variant.
Use `llm serve gemma26` for a direct MLX example.
The catalog chooses among family variants. A specific path or variant
always selects that artifact. Use `llm models sync` after adding/removing
weights, then `llm doctor`. Historical benchmark results describe their measured
artifacts and workloads, not a universal ban on other quantizations or models.

---

## 6. The patches (and why serving used to be unreliable)

`mlx_lm.server` carries four fixes that are **not upstream**. They are recorded
as patches in `patches/mlx_lm/` and applied into
`.venv/lib/python3.13/site-packages/mlx_lm/server.py`:

| Fix | Without it |
| --- | --- |
| `reasoning_content` alias | multi-turn tool use degenerates into verbatim repetition after ~10 turns |
| 2048-token penalty lookback | the repetition penalty cannot see the loop it exists to stop |
| Metal OOM shield | an OOM kills the generation thread; every client hangs for its full timeout |
| Explicit zero penalties | requests cannot disable nonzero server penalty defaults |

The alias one is worth understanding because it caused a bug that looked
unfixable. The server *emits* assistant thinking as `reasoning`. Qwen's chat
template *reads* past thinking from `reasoning_content`. A client that echoes
the server's own field back therefore loses every prior turn's reasoning, so
the model sees a history in which it appears to have thought nothing,
re-derives from scratch each turn, and eventually just repeats itself. One
field renamed was the entire difference between a looping session and a clean
one.

In September 2026, the repository interpreter and Homebrew Python carried
different sets of patches. Using one launcher makes the applied fixes consistent.

**Any reinstall of mlx-lm silently reverts all four** — `pip install -U mlx-lm`,
`uv sync --reinstall`, or a version bump. Nothing prevents that.
Instead `llm doctor` detects it by name:

```
[FAIL] Serving fix reverted: reasoning_content_alias — ... Reapply: .venv/bin/python scripts/apply_serving_patches.py
```

That command restores exactly the missing fixes from `patches/mlx_lm/`. It is
all or nothing: if any patch no longer applies (typically after an mlx-lm
version bump) it writes nothing and names the patch to port by hand.

`serve_local.sh` checks the same markers before every `mlx_lm` launch and
**refuses to start a server that lost a fix**, printing the same command —
applications that start the launcher can report that error directly.
`--allow-unpatched` serves anyway, for measuring
upstream on purpose. The launcher also never falls back to a `python3` or
`mlx_lm.server` found on `PATH`; without the core `.venv` it stops with an
error instead.

One fix was deliberately *dropped*: MLX 0.32.0 compiled its sampler with the
random state captured on the import thread, and since that state is
thread-local the server's generation thread drew the same value every time —
every temperature > 0 request decoded identically. On 2026-09-21, five
identical temperature-0.7 requests on 0.32.2 returned four distinct completions. After
any MLX upgrade, re-check that repeated requests differ before trusting output.

An older edit was *removed* on 2026-09-22: a `_safe_logprob()` wrapper added
during the September showdown for a `Slice indices must be 32-bit integers`
crash that only the Homebrew MLX 0.32.0 server produced. It was slated for
removal when that run finished, then got enforced by accident in the 09-21
consolidation. It was worse than unnecessary: its int32 clamp would read a
*different* token's logprob, and its `0.0` fallback records a failure as
probability 1.0. Nothing here requests logprobs, so removing it changes no
measurement.

---

## 7. When something is wrong

| Symptom | Look here |
| --- | --- |
| Is anything broken? | `llm doctor` — it names reverted fixes and bad paths |
| Launcher says "refusing to serve" | a reinstall reverted a fix; run `.venv/bin/python scripts/apply_serving_patches.py` |
| What is running? | `llm status` — state and loaded model per port |
| Model repeats itself in a long tool session | `llm doctor`; suspect the `reasoning_content` alias |
| Every answer identical at temperature > 0 | the sampler bug in §6; re-measure |
| App freezes on a big paste | context above the ceiling; §4 |
| Server up but nothing completes | dead generation thread; use `--fatal-worker` (both MLX servers) |
| Suddenly very slow prompt processing | `llm restart` |
| Which command will actually run? | add `--dry-run` to `serve_local.sh` |

`--dry-run` is the honest answer to "what is this thing going to do" — it prints
the exact command and exits without starting anything.


## 8. October 4 audit and current runtime

On October 4, the serving environment was pinned to MLX 0.32.3, mlx-lm 0.32.0
and mlx-vlm 0.7.4. All three patches were reapplied and doctor checked after upgrading. A
fourth patch (`04-explicit-zero-penalties`) was added on October 5; all four are
now required.
Nine installed chat variants returned correct short completions before and after
the upgrade; this is not full context, tool-use or quality acceptance.

llama.cpp now uses one slot so `-c` is the per-conversation window. Both text
backends explicitly disable min-p (`0.0`); previously llama.cpp silently used
its native `0.05` while MLX used `0.0`. This is a sampling-policy change: do not
treat new quality measurements as identical to the September configuration.

Muse GGUF now resolves with `glimmer` and uses its card's 1.0 / 0.95 / 64
sampling and neutral penalties. Its reasoning cannot be disabled. Bonsai now
resolves with `bonsai`, with explicit non-thinking Qwen policy. Its 65,536 working
budget is `context_policy.recommended_tokens`, inherited from stock Qwen3.8-27B
(added October 5), not a newly measured maximum.

The Qwen embedding model is intentionally excluded from the chat picker. Serve
it through the same launcher (port 8080 must be free):

```bash
MODEL_ROOT=~/.lmstudio/models
bash scripts/serve_local.sh \
  "$MODEL_ROOT/Qwen/Qwen3-Embedding-8B-GGUF/Qwen3-Embedding-8B-Q8_0.gguf" \
  --embedding
```

This mode uses last-token pooling and a 32K context, and exposes
`POST /v1/embeddings`. Query strings should include a task instruction; document
strings should not. A live probe returned a normalized 4096-dimensional vector.
Use `llm stop --port 8080` when finished.

See [the agent benchmark](AGENTIC_BENCHMARK.md) for repeatable local workflow
comparisons.

### October 5 policy follow-up

Native context is now the default. `llm models inspect MODEL` exposes resolved metadata and source recipes. The VLM wrapper supplies omitted sampler fields, and patch 04 preserves explicit zero penalties.

### Current pins

`pyproject.toml` and `uv.lock` hold the Python versions this was last checked
with: MLX 0.32.5, mlx-lm 0.32.2 and mlx-vlm 0.8.4, with all four text-server
fixes applied. llama.cpp comes from Homebrew. The December checks used 1.1.1
(b12977).

## 9. VLM prefix reuse and new models (October 29)

The core VLM wrapper enables automatic prefix caching in memory, with 7 GiB
retained-cache budget and a 1 GiB reserve. Disk persistence is off.
Explicit APC_ENABLED/APC_MEMORY_MAX_GB/APC_MEMORY_RESERVE_GB/APC_DISK_ENABLED
settings override these defaults. A snapshot costs about 68 KB per token on
Qwen3.8-27B, so the earlier 2 GiB budget stopped at about 31k tokens and every later
request re-read the whole prompt. Above about 55k tokens, Metal headroom is the
limit (`context_policy.compaction_tokens` in the catalog records it); a client
should compact below that. Set APC_ENABLED=0 to compare uncached behavior.
This applies to all clients using the canonical launcher and takes effect on
server restart. Model switches or changed prefixes may still require prefill.
A repeated 3,873-token Qwen prompt reused 3,872 tokens and took 0.44 seconds,
versus 8.96 seconds uncached. This is a bounded synthetic probe, not a workload
benchmark or full-window memory guarantee.

LFM3 post-trained 1.7B sampling now follows its official model card in the
catalog: temperature 0.1, top-k 50, repetition penalty 1.1.
