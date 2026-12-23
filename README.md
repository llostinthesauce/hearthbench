# hearthbench

Serves, inventories and benchmarks local LLMs on Apple Silicon Macs, using MLX and llama.cpp. It's for people who already keep model weights on their own machine and want one command to run them and a consistent way to compare them.

It was built and measured on a single M5 Pro MacBook Pro with 64 GB of memory. Other Macs are untested.

## What it does

- **Finds models.** Scans LM Studio's model folder and skips anything that looks incomplete. For MLX it reads each safetensors header and checks the tensor offsets against the file size, which catches a half-finished download. The GGUF check is lighter. It looks at the file header, a minimum size and whether every shard of a split file is there, so a GGUF that was cut off partway can still get through.
- **Serves them.** `llm serve` picks a backend from the files on disk and starts it on a fixed local port. Family names such as `qwen27` resolve to a preferred build.
- **Repairs `mlx_lm`.** The MLX text server needs four fixes that aren't upstream. They're kept as [patches](patches/mlx_lm/README.md), and the launcher refuses to start `mlx_lm` if one is missing.
- **Tests behavior.** Evals cover tool calling, multi-step agent tasks, reasoning, grounding, long context, instruction following and determinism. Everything is scored by code; no eval uses another model as the judge.
- **Runs everyday tasks.** `llm bench work` gives one or two models the same 15 seeded tasks, such as code review and reconciling data. It can also produce a blind side-by-side review sheet.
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
| `llm update --check` | Compare installed runtimes with current releases |
| `llm pi sync` | Preview matching settings for the Pi coding agent. `--apply` writes them, with backups |

`Local AI.command` opens `llm serve` from Finder with a double-click.

### Benchmarks

```bash
llm bench                                         # interactive menu
llm bench work --model qwen4 --compare qwen27     # 15 everyday tasks, two models
llm bench challenge --fetch --dry-run             # download a small public question set
llm bench challenge --model qwen27                # run it
```

Two of the 15 everyday tasks run the Pi coding agent, so they need it installed. Without `--model`, `work` uses the configured oMLX model and stops if there isn't one. Results go to `results/`, which Git ignores. [docs/BENCHMARKS.md](docs/BENCHMARKS.md) explains the scoring and which numbers can be compared.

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

## Qwen3.8-27B quantization results

In September 2026 I compared nine builds of Qwen3.8-27B to see what lower precision costs. Each was served with a 73,728-token context and scored on eight kinds of task, with thinking off and prompts up to 65,536 tokens.

| Build | Runtime | Disk GB | Output tok/s | Score |
|---|---|---:|---:|---:|
| lmstudio-community MLX 4-bit | mlx_lm | 16.1 | 17.3 | 0.984 |
| mlx-community oQ4 (mixed precision) | mlx_lm | 16.7 | 16.8 | 0.987 |
| lmstudio-community MLX 5-bit | mlx_lm | 19.4 | 14.6 | 0.976 |
| lmstudio-community MLX 6-bit | mlx_lm | 22.8 | 12.6 | 0.985 (7 of 8) |
| lmstudio-community MLX 8-bit | mlx_lm | 29.5 | 9.5 | 0.945 (6 of 8) |
| bartowski Q4_K_M | llama.cpp | 17.4 | 14.9 | 0.984 |
| lmstudio-community Q4_K_M | llama.cpp | 17.7 | 15.4 | 0.938 |
| bartowski Q5_K_M | llama.cpp | 20.9 | 12.9 | 0.987 |
| bartowski Q6_K | llama.cpp | 23.9 | 11.5 | 0.984 |

The score is a plain average of the task types that finished. The 6-bit and 8-bit MLX builds didn't finish all eight, so their scores don't compare directly with the rest.

What I take from it:

- **Most builds tie.** The tests were too easy to separate them, and gaps of a few thousandths mean nothing here. On these tasks the larger files bought no measurable improvement.
- **Output speed falls with size.** The 8-bit MLX build generated text at a little over half the speed of the 4-bit one.
- **The same label can hide a different conversion.** Two publishers' `Q4_K_M` files scored 0.984 and 0.938. The weaker one scored 0.8 on agent tasks and 0.83 on following instructions, where the other scored 1.0 on both.

Some conditions matter when reading the table:

- The llama.cpp builds used an 8-bit KV cache (the memory of earlier tokens), and the MLX builds used full precision. A gap between runtimes isn't purely down to the weights.
- It covers weight quantization only. The runner also has KV-cache, speculative decoding and reasoning experiments, but no results from those are reported here.
- **Running it today won't reproduce these numbers.** The launcher now always serves Qwen3.8-27B with thinking on at `xhigh`, even when the runner asks for it off. Runtimes and sampling defaults have changed since September too.

The method, pinned model revisions and commands are in [docs/QWEN38_SHOWDOWN.md](docs/QWEN38_SHOWDOWN.md).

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
| [Benchmarks](docs/BENCHMARKS.md) | Methods, metrics and scoring |
| [Agent benchmark](docs/AGENTIC_BENCHMARK.md) | A short set of agent tasks |
| [Adding models](docs/ADDING_MODELS.md) | Storage, discovery and catalog fields |
| [Model notes](docs/MODEL_NOTES.md) | Findings for individual models |

## License

[MIT](LICENSE)
