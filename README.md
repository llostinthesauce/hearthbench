# hearthbench

Serves, inventories and benchmarks local LLMs on Apple Silicon Macs, using MLX and llama.cpp. It's for people who already keep model weights on their own machine and want one command to run them and a consistent way to compare them.

It was built and measured on a single M5 Pro MacBook Pro with 64 GB of memory. Other Macs are untested.

[![Scorecard for five local models. The table under Results has the same numbers.](docs/images/scorecard.png)](docs/RESULTS.md)

## What it does

- **Finds models.** Scans LM Studio's model folder and skips anything that looks incomplete. For MLX it reads each safetensors header and checks the tensor offsets against the file size, which catches a half-finished download. The GGUF check is lighter. It looks at the file header, a minimum size and whether every shard of a split file is there, so a GGUF that was cut off partway can still get through.
- **Serves them.** `llm serve` picks a backend from the files on disk and starts it on a fixed local port. Family names such as `qwen27` resolve to a preferred build.
- **Repairs `mlx_lm`.** The MLX text server needs four fixes that aren't upstream. They're kept as [patches](patches/mlx_lm/README.md), and the launcher refuses to start `mlx_lm` if one is missing.
- **Tests behavior.** Evals cover tool calling, multi-step agent tasks, reasoning, grounding, long context, instruction following and determinism. Everything is scored by code; no eval uses another model as the judge.
- **Runs everyday tasks.** `llm bench work` gives one or two models the same 15 seeded tasks, such as code review and reconciling data. It can also produce a blind side-by-side review sheet.
- **Gives one score.** `llm bench score` runs a model through 174 fixed tasks and scores it out of 100. [How the score works](docs/SCORE.md).
- **Keeps a results log.** `llm results` rebuilds [one page](docs/RESULTS.md) from every stored run.
- **Reports gaps.** An unfinished run is marked `exhaustive: false`. An eval that aborted counts as missing, not as zero.

Servers bind to `127.0.0.1` by default, inference is local, and there's no telemetry. A few commands do go online when you ask them to: `llm update --check`, anything with `--fetch`, `llm bench --prepare-tokenizer`, and the showdown's model downloader.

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
| `llm results` | Rebuild the results page and the table above from stored runs |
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
llm bench score --model gemma4e4b                 # all 174 tasks, one score out of 100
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

## Results

The Hearthbench score is out of 100, where 100 means full marks on 174 fixed tasks. [Here's what counts and how](docs/SCORE.md). **[See every result](docs/RESULTS.md)** for the other builds, the conditions and where each file came from.

<!-- results:start -->

| Model | Score | Everyday work | Hard problems | Tools and agents | Challenge questions | Basics | Output tok/s | Full run | Tested |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B, MLX 4-bit | **95 ± 6** | 96% | 100% | 96% | 94% | 87% | 33 | 1 h 38 min | Dec 24, 2026 |
| Qwen4 35B A3B, MLX oQ6e with MTP | **86 ± 7** | 98% | 80% | 86% | 67% | 93% | 58 | 46 min | Dec 24, 2026 |
| Qwen3.8 27B, GGUF Q5_K_M | **85 ± 6** | 80% | 100% | 75% | 67% | 100% | 11 | 6 h 46 min | Dec 24, 2026 |
| Gemma 4 12B, GGUF QAT Q4_0 | **80 ± 7** | 85% | 80% | 78% | 67% | 88% | 28 | 4 h 25 min | Dec 24, 2026 |
| Gemma 4 E4B, MLX 4-bit | **62 ± 8** | 72% | 33% | 73% | 50% | 91% | 41 | 1 h 19 min | Dec 23, 2026 |

The older runs below used only some of those tasks, so they don't have a score:

| Model | Everyday work | Hard problems | Challenge questions | Output tok/s | First answer | Weights | Tested |
|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B, MLX 4-bit | 100% | 14/15 | 17/18 | 18 | 183 s | 20 GB | Dec 19, 2026 |
| Qwen4 35B A3B, MLX oQ6e with MTP | 98% | 11/15 | 14/18 | 71 | 57 s | 49 GB | Dec 19, 2026 |
| NemoChonk Nano 95B A7B Preview, MLX oQ3e with MTP | 96% | 12/15 | 5/6 | 49 | 148 s | 50 GB | Dec 19, 2026 |
| Qwen3.8 27B, GGUF Q5_K_M | 95% | not run | 8/11 | 12 | 113 s | 21 GB | Dec 19, 2026 |

<!-- results:end -->

- **±** is a rough 95% range. If two scores' ranges overlap, call it a tie.
- **Everyday work** is tasks such as code review, reconciling data and using tools.
- **Hard problems** is 15 agent, logic and math tasks with provable answers.
- **Challenge questions** is a small sample of public questions. In the older table some models did fewer rounds, so their totals are smaller.
- **First answer** is how long the model reasoned before its reply started, on a 1,000-token prompt.

Every model runs at its highest reasoning setting.

What the scored runs show:

- **Muse has the top score, but not a proven win.** It's clearly ahead of both Gemmas. Its range still overlaps both Qwens.
- **Qwen4 is the quickest by far.** It finished all 174 tasks in 46 minutes. Qwen3.8 scored about the same and took almost seven hours.
- **Qwen3.8 loses points for double-checking.** It solved every hard problem. But in ten tool workflows it did every step, then read the record once more, which this version counts as a fail.
- **Gemma 4 12B is good at single tool calls and weak at longer jobs.** It got all 23 tool calls right and 3 of 8 agent tasks.
- **The grading code is a little harsh.** An AI model reviewed every answer the top four lost points on. It found four to six right answers per model marked wrong, worth about a point each. Fixing them wouldn't change the order.

What I took from the December 19 runs:

- **Everyday work doesn't separate these four.** They all scored about 95% or more, so look at the harder questions instead.
- **Muse did best on the harder questions and made me wait for it.** Its typical everyday task took 88 seconds, against 13 for Qwen4.
- **Qwen4 is the quickest, but it often adds Markdown to answers that should be bare.** That happened on 7 of its 14 right challenge answers, so a program reading its output has to allow for it.

I also compared nine builds of one model to see what lower precision costs, in the [Qwen3.8-27B study](docs/QWEN38_SHOWDOWN.md#results).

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
| [Results](docs/RESULTS.md) | Every published result, with conditions and sources |
| [Benchmarks](docs/BENCHMARKS.md) | Methods, metrics and scoring |
| [Agent benchmark](docs/AGENTIC_BENCHMARK.md) | A short set of agent tasks |
| [Adding models](docs/ADDING_MODELS.md) | Storage, discovery and catalog fields |
| [Model notes](docs/MODEL_NOTES.md) | Findings for individual models |

## License

[MIT](LICENSE)
