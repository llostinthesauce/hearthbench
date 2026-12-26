# hearthbench

Serves and benchmarks local LLMs on Apple Silicon Macs, using MLX and llama.cpp. It's for people who keep model weights on their own machine and want one command to run them and a consistent way to compare them.

Everything here was measured on one M5 Pro MacBook Pro with 64 GB of memory. Other Macs are untested.

There are two scores, both out of 100 and both graded by code. [How they work](docs/SCORE.md).

- **[Version 2](#version-2-what-does-thinking-buy)** is new and still a draft. It's a short, hard test that runs at every thinking level a model has.
- **[Version 1](#version-1-the-full-test)** is the full test: 174 tasks at a model's highest thinking level.

They're different tests, so don't compare a score from one with a score from the other.

## Version 2: what does thinking buy?

[![Version 2 scores and times for every model at every thinking level. The table below has the same scores.](docs/images/v2.png)](docs/RESULTS.md)

There's an interactive version too. Download [this page](docs/index.html) and open it in a browser to compare any two settings and see how every question went.

<!-- results:v2:start -->

| Model | Thinking off | Thinking low | Thinking medium | Thinking high | Thinking xhigh | Thinking on | Tested |
|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B, MLX 4-bit | — | 85 ± 8 | 95 ± 6 | 95 ± 7 | **97 ± 7** | — | Dec 25, 2026 |
| Qwen3.8 27B, GGUF Q5_K_M | 65 ± 11 | **88 ± 9** | 86 ± 9 | — | 85 ± 8 | — | Dec 25, 2026 |
| Qwen4 35B A3B, MLX oQ6e with MTP | 32 ± 8 | **88 ± 8** | — | 87 ± 9 | 80 ± 12 | — | Dec 24, 2026 |
| Gemma 4 12B, GGUF QAT Q4_0 | 42 ± 9 | — | — | — | — | **67 ± 14** | Dec 24, 2026 |
| Gemma 4 E4B, MLX 4-bit | 17 ± 8 | — | — | — | — | **38 ± 9** | Dec 24, 2026 |

<!-- results:v2:end -->

- **Some thinking helps a lot.** Every model that can turn it off scored over 20 points higher at its best thinking level.
- **More thinking mostly doesn't.** Both Qwens score about the same at low as at any level above it. Muse probably gains a little from low to medium, then stops: medium ties xhigh in a third of the time.
- **A model can think itself out of room.** With thinking on, Gemma 4 12B hit the length limit on 8 of 36 questions. That's most of the points it lost.

A model's best level is in bold. The ± is a rough 95% range, so where two overlap, call it a tie.

## Version 1: the full test

[![Scorecard for version 1. The table below has the same numbers.](docs/images/scorecard.png)](docs/RESULTS.md)

<!-- results:v1:start -->

| Model | Score | Everyday work | Hard problems | Tools and agents | Challenge questions | Basics | Output tok/s | Full run | Tested |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B, MLX 4-bit | **95 ± 6** | 96% | 100% | 96% | 94% | 87% | 33 | 1 h 38 min | Dec 24, 2026 |
| Qwen4 35B A3B, MLX oQ6e with MTP | **86 ± 7** | 98% | 80% | 86% | 67% | 93% | 58 | 46 min | Dec 24, 2026 |
| Qwen3.8 27B, GGUF Q5_K_M | **85 ± 6** | 80% | 100% | 75% | 67% | 100% | 11 | 6 h 46 min | Dec 24, 2026 |
| Gemma 4 12B, GGUF QAT Q4_0 | **80 ± 7** | 85% | 80% | 78% | 67% | 88% | 28 | 4 h 25 min | Dec 24, 2026 |
| Gemma 4 E4B, MLX 4-bit | **62 ± 8** | 72% | 33% | 73% | 50% | 91% | 41 | 1 h 19 min | Dec 23, 2026 |

<!-- results:v1:end -->

- **Muse has the top score, but not a proven win.** It's clearly ahead of both Gemmas. Its range still overlaps both Qwens.
- **Qwen4 is the quickest by far.** It finished in 46 minutes. Qwen3.8 scored about the same and took almost seven hours.
- **Gemma 4 12B is good at single tool calls and weak at longer jobs.** It got all 23 tool calls right and 3 of 8 agent tasks.

## Before the score

The published runs from April to December 2026, one row per model. They used different tasks and settings, so I put them all in the same units, percent right and tokens a second, but didn't turn them into scores. Use this to see what's been tried, not to rank models.

<!-- results:history:start -->

| Model | Build | Builds tried | Small tests | Everyday work | Hard problems | Challenge questions | Output tok/s | Weights | Last run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | MLX 4-bit | 1 | — | 100% | 93% | 94% | 18 | 20 GB | Dec 19, 2026 |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | 1 | — | 96% | 80% | 83% | 49 | 50 GB | Dec 19, 2026 |
| Qwen3.8 27B | GGUF Q5_K_M | 8 | 99% | 95% | — | 73% | 12 | 21 GB | Dec 19, 2026 |
| Qwen4 35B A3B | MLX oQ6e with MTP | 2 | 96% | 98% | 73% | 78% | 71 | 49 GB | Dec 19, 2026 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_M | 4 | 96% | — | — | — | 68 | 22 GB | Dec 4, 2026 |
| Gemma 4 12B | GGUF QAT Q4_0 | 1 | — | — | — | — | 32 | 7 GB | Nov 13, 2026 |
| Gemma 4 E4B | MLX 4-bit | 1 | — | — | — | — | 51 | 7 GB | Nov 13, 2026 |
| Muse Glimmer 30B | GGUF Q4_K_M | 2 | — | — | — | — | 16 | 17 GB | Nov 13, 2026 |
| Gemma 4 26B A4B | GGUF QAT UD-Q4_K_XL | 4 | — | — | — | — | 75 | 14 GB | Jun 13, 2026 |
| Gemma 4 31B | MLX 4-bit | 3 | — | — | — | — | 9 | 18 GB | Jun 13, 2026 |
| Qwen3.5 27B | MLX 4-bit | 1 | — | — | — | — | 15 | 16 GB | Jun 13, 2026 |
| Qwen3.5 35B A3B | MLX 4-bit | 2 | — | — | — | — | 99 | 20 GB | Jun 13, 2026 |
| Gemma 4 31B base | MLX 4-bit | 1 | — | — | — | — | 14 | 18 GB | May 8, 2026 |
| Granite 4.0 H Tiny | MLX 4-bit | 3 | — | — | — | — | 102 | 4 GB | May 8, 2026 |
| Qwen3.6 27B | GGUF Q4_K_M | 2 | — | — | — | — | 15 * | 16 GB | May 8, 2026 |

<!-- results:history:end -->

A dash means there's no full result. **Small tests** averages eight short sets, such as tool calls and finding a fact. A star marks a speed measured on the engine alone, without a server. [Every result](docs/RESULTS.md) has the other builds, the conditions and where each file came from.

## What it does

- **Finds models.** Scans LM Studio's model folder and skips anything that looks incomplete. The check is thorough for MLX. For GGUF it's lighter, so a file that was cut off partway can still get through.
- **Serves them.** `llm serve` picks a backend from the files on disk and starts it on a fixed local port. Family names such as `qwen27` resolve to a preferred build.
- **Repairs `mlx_lm`.** The MLX text server needs four fixes that aren't upstream. They're kept as [patches](patches/mlx_lm/README.md), and the launcher refuses to start `mlx_lm` if one is missing.
- **Scores them.** Tool calls, agent tasks, reasoning, long documents and everyday work, all graded by code. No model judges another.
- **Reports gaps.** An unfinished run is marked as unfinished. A test that failed to run counts as missing, not as zero.

Servers bind to `127.0.0.1` by default, inference is local, and there's no telemetry. Nothing goes online unless you ask it to check for updates or download models, question sets or a tokenizer.

## Quick start

You need:

- an Apple Silicon Mac
- Python 3.13 and [`uv`](https://docs.astral.sh/uv/)
- `llama-server` for GGUF models: `brew install llama.cpp`
- models under `~/.lmstudio/models/<org>/<model>/`, which is LM Studio's layout

### One-time setup

```bash
git clone https://github.com/llostinthesauce/hearthbench.git
cd hearthbench
uv sync --locked --extra test --python 3.13
.venv/bin/python scripts/apply_serving_patches.py       # the four mlx_lm fixes
.venv/bin/python llm.py shortcuts sync --apply          # installs `llm` in ~/.local/bin
```

`~/.local/bin` has to be on your `PATH`. The shortcuts point at this checkout, so run that last line again if you move the folder. To change the model folder or the ports, copy `configs/local.example.toml` to `configs/local.toml`, which Git ignores.

### First run

```bash
llm models sync     # register what's on disk
llm doctor          # check runtimes, fixes, storage and endpoints
llm serve           # pick a model
```

Any OpenAI-compatible client can now use `http://127.0.0.1:8080/v1` for llama.cpp or `http://127.0.0.1:8085/v1` for MLX.

## Usage

| Command | What it does |
|---|---|
| `llm serve gemma26` | Serve a model by family, alias or path. `--dry-run` prints the command without starting anything |
| `llm serve --pick` | Choose a model and backend from a menu |
| `llm status` | Show what's running on each port, and which model |
| `llm use qwen27 --port 8085` | Swap the model on a port |
| `llm stop --all` | Stop every server started from here |
| `llm doctor` | Read-only check for missing fixes, bad paths and unsafe endpoints |
| `llm models sync` | Rescan after adding or removing weights |
| `llm models inspect qwen27 --backend llamacpp` | Show the resolved context and sampling settings, and where each came from |
| `llm results` | Rebuild the results page and the tables above from stored runs |
| `llm update --check` | Compare installed runtimes with current releases |
| `llm pi sync` | Preview matching settings for the Pi coding agent. `--apply` writes them, with backups |

`Local AI.command` opens `llm serve` from Finder with a double-click.

### Benchmarks

```bash
llm bench                                         # interactive menu
llm bench work --model qwen4 --compare qwen27     # 15 everyday tasks, two models
llm bench challenge --fetch --dry-run             # download a small public question set
llm bench challenge --model qwen27                # run it
llm bench score --model gemma4e4b --quick         # check the setup for a score run
llm bench score --model gemma4e4b                 # version 1: all 174 tasks
llm bench score --model gemma4e4b --draft         # version 2: every thinking level
```

Two of the 15 everyday tasks run the Pi coding agent, so they need it installed. Without `--model`, `work` uses the configured oMLX model and stops if there isn't one. Results go to `results/`, which Git ignores, and `llm results` adds them to the results page. [docs/BENCHMARKS.md](docs/BENCHMARKS.md) explains the scoring and which numbers can be compared.

## How it works

```mermaid
flowchart LR
    CLI[llm CLI and menus] --> L[scripts/serve_local.sh]
    B[Benchmark runners] --> L
    R[(Model catalog<br/>and local registry)] --> L
    L --> A["llama.cpp :8080"]
    L --> M["mlx_lm or mlx_vlm :8085"]
    L --> O["oMLX :18333, optional"]
    C[OpenAI-compatible clients] --> A
    C --> M
    C --> O
```

Everything that starts a model goes through one script, `scripts/serve_local.sh`. An earlier setup had two Python environments carrying different halves of the same `mlx_lm` fixes, which made failures hard to trace. With one launcher, the benchmarks measure the same server you use day to day.

The model list is split in two. `configs/model_catalog.json` is committed and holds matching rules, sampling settings and preferred builds. `configs/models.local.json` is generated and holds the real paths on your machine.

The fixes cover problems found in use:

| Fix | Without it |
|---|---|
| `reasoning_content` alias | Qwen loses its earlier reasoning in long tool sessions and starts repeating itself |
| Server-side penalties | The default 20-token window can't see reasoning loops that recur 1,000 to 1,200 tokens apart |
| Metal out-of-memory shield | The generation thread dies and every client waits for its own timeout |
| Explicit zero penalties | A request can't switch off a penalty the server sets by default |

Reinstalling `mlx-lm` silently removes all four. `llm doctor` names any that are missing, and `scripts/apply_serving_patches.py` puts them back.

## Configuration

Settings live in `configs/local.toml`. Without that file, the defaults below apply.

| Setting | Default | Meaning |
|---|---|---|
| `models.root` | `~/.lmstudio/models` | Where to look for weights |
| `endpoints.llamacpp.base_url` | `http://127.0.0.1:8080/v1` | llama.cpp server |
| `endpoints.mlx.base_url` | `http://127.0.0.1:8085/v1` | MLX server |
| `endpoints.omlx.base_url` | `http://127.0.0.1:18333/v1` | Optional oMLX app |
| `endpoints.lmstudio.base_url` | `http://127.0.0.1:1234/v1` | LM Studio. `llm stop` leaves it alone |
| `serving.omlx.default_model` | unset | If set, a bare `llm serve` starts oMLX instead of the picker |

To give your own models names, aliases and sampling settings, see [docs/ADDING_MODELS.md](docs/ADDING_MODELS.md#models-only-you-use).

## Project layout

```text
llm.py               the `llm` command
bench_tui.py         interactive benchmark menu
scripts/             launcher, model registry, benchmark runners, reports
evals/               the evals, plus most of the test suite
configs/             model catalog, benchmark profiles, example settings
patches/mlx_lm/      the four server fixes
webgui/              older browser interface, started with `llm web`
docs/                guides
```

## Limits

- Long prompts can run out of memory on a 64 GB Mac. In early tests, 131,072-token prompts exhausted Metal memory on MLX. The limit depends on the model, build and backend.
- `--ctx` sets the context for llama.cpp only. MLX grows its cache as needed.
- The optional HumanEval benchmark runs code written by the model. It has timeouts and resource limits, but it isn't a security sandbox. It only runs if you pass `--allow-code-execution`.
- Scores are for comparing models on your own machine. They aren't leaderboard results.

## Development

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/smoke_test.py
```

The smoke test is a static check. It compiles every script, looks for duplicated prompts and mismatched CSV columns, and fails if a tracked file contains a local path or something that looks like a credential. [CONTRIBUTING.md](CONTRIBUTING.md) covers conventions and how to add an eval.

| Guide | Covers |
|---|---|
| [Serving](docs/SERVING.md) | Ports, lifecycle, every setting and the `mlx_lm` fixes |
| [Scores](docs/SCORE.md) | What versions 1 and 2 ask, how they grade and how to run them |
| [Results](docs/RESULTS.md) | Every published result, with conditions and sources |
| [Benchmarks](docs/BENCHMARKS.md) | Methods, metrics and scoring |
| [Agent benchmark](docs/AGENTIC_BENCHMARK.md) | A short set of agent tasks |
| [Adding models](docs/ADDING_MODELS.md) | Storage, discovery and catalog fields |
| [Model notes](docs/MODEL_NOTES.md) | Findings for individual models |

## License

[MIT](LICENSE)
