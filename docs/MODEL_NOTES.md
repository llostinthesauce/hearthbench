# Model Notes

Landscape survey as of **2026-07-28**, filtered to what is worth benchmarking on
a single machine. Sizes assume ~64 GB unified memory, which caps you around
45 GB of weights once you leave room for KV cache at long context.

Model claims below come from vendor announcements and model cards. Nothing here
is a measured result from this repo — that is what running it produces.

---

## Muse Glimmer 1.5 30B

Use the [pinned MLX 4-bit conversion](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607)
as `muse15` in oMLX and `omlx/muse15` in Pi. The [Meta model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
recommends temperature 1, top-p 0.95 and top-k 64. The 1.5 template
uses `reasoning_effort` with Low, Medium, High and XHigh. The tested profile locks XHigh. Pi enables native image input when its `extensions/muse-vision.ts`
links to `scripts/muse-vision.ts` and the encoder is enabled. The extension pads
local images to a square (up to 1536 pixels per side) for the conversion's
documented non-square issue. The signed runtime stays unchanged. Other clients
should use square images until the installed loader honors `use_ij_pos_encoding`.
Use `llm bench work --compare qwen4-35b-oq6e` for a local comparison with Muse. Published results use a different recipe.

## NemoChonk Nano 95B A7B Preview

The optional [oQ3e MTP build](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp/tree/d671703f746d6f03658c40ad8262ce98b5258ee6)
requires oMLX 0.8.6 or newer. Keep the original artifact directory name in
the oMLX model root. Set its alias to `nemochonk`, keep the VLM loader
with `skip_vision_encoder=true` for text only, enable native MTP, and leave it unpinned and non-default.
The limits are 65,536 total tokens and 16,384 output tokens. The
[Mistral defaults](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
are temperature 1, top-p 1, min-p 0.005 and High reasoning. Leave top-k
disabled and repetition penalty neutral. The tested profile pins Max reasoning.

Run `llm models inspect nemochonk` to check the local profile. If the service
is stopped, `llm serve nemochonk` starts the shared catalog. Send
`model="nemochonk"` in the client request to load it. The daily alias stays
unchanged. Configured context is separate from tested prompt length.

## Local Qwen4-35B-A3B

In Pi, select `omlx/qwen4-35b-oq6e` to use the Qwen4 oQ6e MTP
variant at xhigh with 196,608 context and up to 65,536 generated tokens.
The [local capacity tests](SERVING.md#omlx-and-pi) describe the measured
inputs and remaining memory. The model's published budgets for thinking and
answering are separate. The clients here use a combined ceiling.

`llm serve qwen4` selects the [ggml-org Q4_K_M GGUF and vision projector](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/139730111990ae9f6dee8c4660d15a3b7a127c95).
The current Homebrew llama.cpp 1.1.1 (b12977) serves this model. The
machine-local `[serving.llamacpp.models.qwen4_35b_moe]` setting allocates a
262,144-token window. The weights declare 1,048,576. `llm serve qwen4 --ctx N`
overrides the local allocation. [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)

The installed template defaults to `high`. Local policy requires `xhigh` on
both the GGUF and oMLX variants. The launcher uses the card's thinking recipe
(temperature 1.0, top-p 0.95, top-k 20, min-p 0.0, presence penalty 0.0,
repetition penalty 1.0). The [serving guide](SERVING.md#thinking-and-reasoning-effort)
describes how the lock handles client overrides.

For tools, send OpenAI-compatible `tools` with `type: "function"`, a
function name and an object-shaped JSON Schema in `function.parameters`.
Read `choices[0].message.tool_calls` and pass each tool result back with
`role: "tool"` and the matching `tool_call_id`. The GGUF's embedded template
renders Qwen4's native function and parameter tags.
[Qwen4 tool example](https://huggingface.co/blog/qwen4#tool-calling)

The 32,768-token launch passed a text completion, a structured
weather-tool call and result, and an inline PNG test on the older b12973 build
on December 4. The Homebrew build passed the same checks later that month.

## Worth testing now

### Poolside Laguna XS 2.1 — 33B-A3B MoE

Released 2026-07-02, OpenMDW-1.1, 256K context. Purpose-built for agentic coding
on a single machine, which makes it the most direct rival to a Qwen3.6-35B-A3B
setup — same active-parameter budget, same use case, different training.

```bash
hf download poolside/Laguna-XS-2.1-GGUF --include "*Q4_K_M*" \
  --local-dir ~/.lmstudio/models/poolside/Laguna-XS-2.1-GGUF
```

In `configs/model_catalog.json` as `laguna_xs_33b_moe` (aliases: `laguna`,
`laguna-xs`). Discovery matches it automatically once the file is on disk.

> **Tested 2026-07-28 and it does not work through the chat endpoint on
> llama.cpp b10090.** The model loads and generates; the OpenAI-compatible chat
> API returns empty content.

What we measured on `Laguna-XS-2.1-Q4_K_M.gguf`:

| Probe | Result |
|---|---|
| Model loads | yes — `general.architecture = laguna`, pre-tokenizer `laguna` |
| `POST /completions` (raw, no template) | **works** — correct Python, ~75–82 tok/s |
| `POST /v1/chat/completions` | `content: ""`, `finish_reason: "length"`, full token budget consumed |
| With `reasoning_format: "none"` | `content: "<think>"` and nothing further |
| `chat_template_kwargs: {enable_thinking: false}` | no change |
| Empty system message (template's documented opt-out) | no change |
| Server-level `--reasoning-format none` | no change |

Two things in the GGUF explain it. The embedded template ends every prompt with
`<assistant><think>` — it opens a thinking block unconditionally, ignoring its
own `enable_thinking` default of `false`. The model then emits a second literal
`<think>` and never closes it, so llama.cpp's reasoning parser consumes the rest
of the generation and hands back nothing. Compounding it, the metadata sets
`bos_token_id = 2` and `eos_token_id = 2` — **the same id for both** — with
`add_bos_token = true`.

**The MLX build does not work either.** `AtomicChat/Laguna-XS-2.1-MLX-5bit`
(21 GB) was downloaded and tested on mlx-lm 0.31.3:

| Probe | Result |
|---|---|
| `mlx_lm.server` starts, `GET /v1/models` | 200 — but the port binds before any model is loaded |
| `POST /v1/chat/completions` | never returns; timed out at 480s |
| Server process memory after 10 min | 0.2% of 64 GB, 2.5s CPU — **the weights were never loaded** |
| `config.json` `model_type` | `laguna` (`LagunaForCausalLM`) |
| `import mlx_lm.models.laguna` | **ModuleNotFoundError** — mlx-lm has no handler for this architecture |

**Practical status: Laguna XS 2.1 is not runnable by this harness on either
backend today.** llama.cpp loads it but the chat endpoint returns empty content;
mlx-lm has no `laguna` module at all, so the server accepts connections and then
hangs forever. Raw `llama.cpp /completions` is the only path that produces text.

Re-test when llama.cpp gains a `laguna` chat-format handler, Poolside ships a
corrected template, or mlx-lm adds `mlx_lm/models/laguna.py`.

> A useful side effect: `mlx_lm.server` answers `/v1/models` with 200 *before
> loading any weights*, exactly like llama-server does while loading. This is
> why readiness here is a real one-token completion — that probe correctly
> refused to call this server ready, where a `/v1/models` check would have
> declared it up and then hung on the first prompt.

### Cohere North Mini Code 1.0 — 30B-A3B MoE

Released 2026-06-09, Apache-2.0, 256K context / 64K max output. Tuned for agentic
software engineering and terminal work.

> **Blocked on tooling.** The GGUF uses the `cohere2moe` architecture, which
> stock llama.cpp cannot load until PR #24260 merges. Build from that branch, or
> use the official `w4a16` / `fp8` checkpoints on a different runtime.

In the catalog as `north_mini_code_30b_moe` (aliases: `north`, `north-mini`).

### Gemma 4 — the re-pull, actually measured

On **2026-07-15/16** Google republished Gemma 4 **under the same names with no
version bump**: chat-template fixes, tool-calling fixes, a vision token-budget
option, and Flash Attention 4 on Hopper GPUs. The obvious advice is "re-pull
everything before trusting any Gemma number."

We tested that advice on `unsloth/gemma-4-26B-A4B-it-qat-GGUF` (UD-Q4_K_XL),
comparing a 2026-06-12 checkout against a fresh 2026-07-28 download:

| | Stale (Jun 12) | Fresh (Jul 28) |
|---|---|---|
| File size | 14,249,045,120 B | 14,249,047,104 B |
| `ifeval_local` scored / truncated | 2 / 2 | 2 / 2 |
| Which prompts truncated | cases 2, 3 | cases 2, 3 |
| Per-case latency | ~50 s | ~50 s |

**The file changed by 1,984 bytes. The behaviour did not** — same prompts
truncate, same scores, same timings. So for this community GGUF, the re-pull
bought nothing measurable. Either the requantization predates Google's change,
or the change does not survive into this quant.

Take this as the general lesson: *"newer weights are better" is a hypothesis,
and this repo exists to test hypotheses like it rather than repeat them.* The
advice may still hold for the official Google checkpoints or the MLX
conversions — those have not been tested here.

**Separately, and reproducibly:** Gemma 4 26B A4B enters very long reasoning on
constraint-following prompts. Asked to write a paragraph without commas, it
consumed a full 3,072-token budget in `reasoning_content` and emitted no answer
at all — on both stale and fresh weights. Budget accordingly
(`bench_quality.py --token-scale 4` or higher), and see
[BENCHMARKS.md](BENCHMARKS.md) on why the harness reports these as unscored
rather than wrong.

---

## Too large for 64 GB

Everything else released in this window is frontier-scale. Listed so the survey is
complete, not because you can run them:

| Model | Org | Date | Size | Context |
|---|---|---|---|---|
| Kimi K3 | Moonshot AI | 2026-07-17 | 2.8T total | 1M |
| Inkling | Thinking Machines Lab | 2026-07-15 | 975B / 41B active | — |
| Hunyuan Hy3 | Tencent | 2026-07-06 | 295B / 21B active | 256K |
| Nemotron 3 Ultra | NVIDIA | 2026-06-04 | 550B / 55B active | 1M |
| GLM-5.2 | Z.ai | 2026-06-16 | 753B / ~40B active | 1M |
| DeepSeek V4 Pro | DeepSeek | 2026-04-24 | 1.6T / 49B active | 1M |

Hunyuan Hy3 is the closest to feasible at ~150 GB for 4-bit — still roughly triple
a 64 GB budget. A Thunderbolt-5 multi-Mac cluster is the only local path to these.

Mistral has confirmed a new "fat but sparse" MoE family entering early access in
July 2026, with a broader release expected later in the summer. Parameter count,
license, and benchmarks are all undisclosed. **Worth watching** — if it lands in
the 30–40B-total range it goes straight onto the test list.

---

## What to measure when you add one

A new model is not "better" because it is newer. Run the join:

```bash
bash scripts/serve_local.sh laguna --backend llamacpp &
python3 scripts/bench_quality.py --model laguna --evals tier1 tier2 --fetch
python3 scripts/bench_llamacpp_api.py --model laguna --passes micro normal high
python3 scripts/aggregate_results.py results/
```

Three questions the combined report answers that a throughput number cannot:

1. **Is the advertised context real?** `niah` by context length. A 256K claim
   that collapses at 32K changes which model you pick for large-repo work.
2. **Did the quant survive?** Compare `gsm8k` and `ifeval_local` across quants of
   the *same* model. Arithmetic and constraint-following break first.
3. **Is it reproducible?** `determinism` at temp 0. A stack that is fast but
   irreproducible makes every other number you collect noisy.

---

## Sources

- [LLM Releases tracker](https://www.llm-releases.com/)
- [July 2026 open-weight wave](https://www.digitalapplied.com/blog/open-weight-model-wave-july-2026-momentum-tracker)
- [poolside/Laguna-XS-2.1](https://huggingface.co/poolside/Laguna-XS-2.1) · [GGUF](https://huggingface.co/poolside/Laguna-XS-2.1-GGUF) · [MLX 5-bit](https://huggingface.co/AtomicChat/Laguna-XS-2.1-MLX-5bit)
- [CohereLabs/North-Mini-Code-1.0](https://huggingface.co/CohereLabs/North-Mini-Code-1.0) · [GGUF](https://huggingface.co/bartowski/North-Mini-Code-1.0-GGUF)
- [Gemma 4 stealth update](https://the-decoder.com/gemma-4-gets-a-stealth-update-that-fixes-tool-calling-bugs-and-truncated-responses-under-the-same-name/)
- [Mistral open-weight launch confirmation](https://aiweekly.co/alerts/mistral-confirms-open-weight-model-launch-as-arr-tops-400m)
