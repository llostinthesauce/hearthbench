# hearthbench

Serves and benchmarks local LLMs on Apple Silicon Macs, using MLX and llama.cpp. It's for people who keep model weights on their own machine and want one command to run them and a consistent way to compare them.

Everything here was measured on one M5 Pro MacBook Pro with 64 GB of memory. Other Macs are untested.

## Results

Five local models are scored out of 100 on two tests, both graded by code. The tests are different, so compare models within a picture, not between the two. [How the scores work](docs/SCORE.md).

Below the scores are the [older results](#older-results), back to April 2026.

- **Muse Glimmer 1.5 30B has the top score on both.** On version 2, its medium setting ties its highest one in a third of the time.
- **Qwen4 35B A3B is the best value.** It scores about the same as Qwen3.8 27B and finishes many times faster.
- **Turn thinking on, but don't turn it all the way up.** It added about 20 points or more on every model that can turn it off. Going past low didn't help either Qwen.

### Version 2: 36 hard questions at every thinking level

[![Version 2: score, points by kind of work, and time for each model at every thinking level.](docs/images/v2.png)](docs/RESULTS.md#hearthbench-score-v2)

### Version 1: 174 tasks at the highest thinking level

[![Version 1: score, points by kind of work, speed, time and size for each model.](docs/images/scorecard.png)](docs/RESULTS.md#hearthbench-score-v1)

### Both scores, side by side

<!-- results:scores:start -->

| Model | V2 | V1 | Everyday | Hard | Tools | Challenge | Basics | Tok/s | GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | **97** | **95** | 96% | 100% | 96% | 94% | 87% | 33 | 20 |
| Qwen3.8 27B | **88** | **85** | 80% | 100% | 75% | 67% | 100% | 11 | 21 |
| Qwen4 35B A3B | **88** | **86** | 98% | 80% | 86% | 67% | 93% | 58 | 49 |
| Gemma 4 12B | **67** | **80** | 85% | 80% | 78% | 67% | 88% | 28 | 7 |
| Gemma 4 E4B | **38** | **62** | 72% | 33% | 73% | 50% | 91% | 41 | 7 |

<!-- results:scores:end -->

V2 shows a model's best thinking level. V2 and V1 come from different tests, so compare them down a column, not across. Everyday to Basics are the parts of version 1. Tok/s is output speed, and GB is the size on disk.

### Older results

I started with speed tests in April 2026, and the quality tests changed several times before version 1. These tables hold those older tests. They measure different things, so don't compare them with the scores above or with each other. [What I left out, and why](docs/RESULTS.md#what-isnt-here).

#### Earlier runs of the version 1 tests, December

<!-- results:earlier:start -->

| Model | Build | Everyday | Hard | Challenge | Small |
|---|---|---:|---:|---:|---:|
| Qwen4 35B A3B | MLX oQ6e with MTP | 98% | 73% | 78% | 96% |
| Muse Glimmer 1.5 30B | MLX 4-bit | 100% | 93% | 94% |  |
| Qwen3.8 27B | GGUF Q5_K_M | 95% |  | 73% | 99% |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | 96% | 80% | 83% |  |
| Qwen4 35B A3B | GGUF Q4_K_M | 100% |  |  | 95% |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_M |  |  |  | 96% |

<!-- results:earlier:end -->

These use the same kinds of test as version 1, with fewer tasks and other settings. Everyday is 15 tasks, Hard is 15 problems, Challenge is 6 to 18 public questions, and Small averages eight short suites. All of it is graded by code.

I haven't turned these into estimated scores. NemoChonk is the only model without a score that has enough of the parts, and where a model has both, single parts were up to 15 points apart.

#### Qwen3.8 27B at nine sizes, September

<!-- results:sizes:start -->

| Model | Build | GB | Average | Tok/s | Tok/s at 32K |
|---|---|---:|---:|---:|---:|
| Qwen3.8 27B | MLX 4-bit | 16.1 | 98.4 | 17.3 | 15.2 |
| Qwen3.8 27B | MLX oQ4 | 16.7 | 98.7 | 16.8 | 14.9 |
| Qwen3.8 27B | GGUF Q4_K_M (bartowski) | 17.4 | 98.4 | 14.9 | 12.9 |
| Qwen3.8 27B | GGUF Q4_K_M (lmstudio-community) | 17.7 | 93.8 | 15.4 | 13.2 |
| Qwen3.8 27B | MLX 5-bit | 19.4 | 97.6 | 14.6 | 13.1 |
| Qwen3.8 27B | GGUF Q5_K_M | 20.9 | 98.7 | 12.9 | 11.3 |
| Qwen3.8 27B | MLX 6-bit | 22.8 | 98.5 (7 of 8) | 12.6 | 11.4 |
| Qwen3.8 27B | GGUF Q6_K | 23.9 | 98.4 | 11.5 | 10.2 |
| Qwen3.8 27B | MLX 8-bit | 29.5 | 94.5 (6 of 8) | 9.5 | 9.1 |

<!-- results:sizes:end -->

Eight short suites, graded by code, with thinking off. Average is out of 100. Seven of the nine builds are within about a point of each other, so the bigger files cost speed and gained nothing I could measure. The two lower ones dropped points on agent tasks, and one of them on following instructions too. Two builds didn't finish every suite. [The full study](docs/QWEN38_SHOWDOWN.md#results).

#### Written answers graded by another AI, April and May

Another model marked these answers for correctness, depth and clarity, shown here out of 100. That makes them the weakest results here.

**April.** Thirteen questions, with replies cut off at 600 tokens. About seven in ten Qwen3.6 replies, and some from Qwen3.5 9B, were still reasoning at that point, so the judge mostly marked Qwen3.6's notes and not its answers. The judge was Qwen3.6 35B A3B itself, and it gave its own build anywhere from 56 to 89. Don't rank models by this one.

<!-- results:april:start -->

| Model | Build | Lowest run | Highest run | Runs |
|---|---|---:|---:|---:|
| Gemma 4 26B A4B | GGUF UD-Q4_K_M | 60 | 76 | 4 |
| Gemma 4 26B A4B | GGUF UD-Q6_K | 67 | 67 | 1 |
| Gemma 4 31B | GGUF Q4_K_M | 70 | 73 | 3 |
| Qwen3 Coder 30B A3B | GGUF UD-Q4_K_XL | 68 | 71 | 3 |
| Qwen3 Coder Next | GGUF UD-IQ4_XS | 69 | 74 | 2 |
| Qwen3.5 9B | GGUF Q4_K_M | 72 | 88 | 2 |
| Qwen3.5 9B | MLX 8-bit | 76 | 80 | 2 |
| Qwen3.6 27B | GGUF Q4_K_M | 89 | 90 | 2 |
| Qwen3.6 27B | GGUF UD-Q4_K_XL | 81 | 81 | 1 |
| Qwen3.6 27B | GGUF Q8_0 | 89 | 89 | 1 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_M | 56 | 89 | 5 |

<!-- results:april:end -->

**May.** The same questions and nine more, with full-length replies. The judge was DeepSeek V4 Pro. Many of its grades couldn't be read, so each score allows for which questions that build had graded. Treat gaps of less than ten points as ties.

<!-- results:may:start -->

| Model | Build | Score | Questions graded |
|---|---|---:|---:|
| Qwen3.6 27B | GGUF Q4_K_M | 93 | 14 of 22 |
| Gemma 4 26B A4B | GGUF UD-Q4_K_M | 92 | 14 of 22 |
| Qwen3.5 9B | GGUF Q4_K_M | 92 | 11 of 22 |
| Qwen3.6 35B A3B | GGUF Q4_K_M | 91 | 8 of 22 |
| Qwen3.6 35B A3B | GGUF Q8_0 | 89 | 15 of 22 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_M | 87 | 17 of 22 |
| Qwen3.6 35B A3B | GGUF MXFP4 | 86 | 13 of 22 |
| Granite 4.0 H Tiny | GGUF Q4_K_M | 75 | 6 of 22 |

<!-- results:may:end -->

#### Speed of every build, April to December

<!-- results:speed:start -->

| Model | Build | GB | Engine | Server | Reading |
|---|---|---:|---:|---:|---:|
| Devstral Small 2 24B | GGUF UD-Q4_K_XL | 14 | 18 |  | 238 |
| Gemma 4 12B | GGUF QAT Q4_0 | 7 | 33 | 28 | 802 |
| Gemma 4 12B | MLX 8-bit | 13 |  | 21 |  |
| Gemma 4 26B A4B | GGUF QAT UD-Q4_K_XL | 14 | 85 | 75 | 1,161 |
| Gemma 4 26B A4B | MLX 4-bit | 15 | 78 | 76 |  |
| Gemma 4 26B A4B | GGUF UD-Q4_K_M | 17 | 59 |  | 1,342 |
| Gemma 4 26B A4B | MLX QAT 6-bit | 22 | 61 | 59 |  |
| Gemma 4 26B A4B | GGUF UD-Q6_K | 23 | 55 |  | 1,257 |
| Gemma 4 31B | GGUF Q4_K_M | 18 | 14 |  | 247 |
| Gemma 4 31B | MLX 4-bit | 18 | 9 | 9 |  |
| Gemma 4 31B | GGUF Q6_K | 25 | 10 |  | 296 |
| Gemma 4 31B base | MLX 4-bit | 18 |  | 14 |  |
| Gemma 4 E4B | GGUF Q4_K_M | 5 | 67 |  | 1,516 |
| Gemma 4 E4B | MLX 4-bit | 7 |  | 41 |  |
| Gemma 4 E4B | MLX 8-bit | 9 | 48 ‡ |  |  |
| Granite 4.0 H Tiny | MLX 4-bit | 4 | 164 | 102 |  |
| Granite 4.0 H Tiny | GGUF Q4_K_M | 4 | 106 |  | 2,039 |
| Granite 4.0 H Tiny | GGUF Q6_K | 6 | 99 |  | 2,002 |
| Granite 4.1 8B | GGUF Q6_K (imatrix) | 7 | 34 |  | 434 |
| Hemmingway-1 27B | MLX 6-bit | 22 | 12 |  |  |
| Muse Glimmer 1.5 30B | MLX 4-bit | 20 |  | 33 |  |
| Muse Glimmer 30B | GGUF Q4_K_M | 17 | 16 | 16 | 349 |
| Muse Glimmer 30B | MLX 4-bit | 19 |  | 17 |  |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | 50 |  | 49 |  |
| Nemotron 3 Nano 30B A3B | GGUF Q4_K_M | 24 | 67 |  | 1,103 |
| Qwen3 Coder 30B A3B | GGUF UD-Q4_K_XL | 18 | 81 |  | 552 |
| Qwen3 Coder Next | GGUF UD-IQ3_S | 30 | 54 |  | 1,018 |
| Qwen3 Coder Next | GGUF UD-IQ4_XS | 38 | 50 |  | 1,030 |
| Qwen3 Coder Next | GGUF Q4_K_M | 48 | 56 |  | 987 |
| Qwen3 Coder Next | GGUF UD-Q4_K_XL | 50 | 47 |  | 1,011 |
| Qwen3.5 27B | MLX 4-bit | 16 | 18 | 15 |  |
| Qwen3.5 35B A3B | MLX 4-bit | 20 | 102 | 99 |  |
| Qwen3.5 35B A3B | MLX 6-bit | 29 | 62 | 37 |  |
| Qwen3.5 9B | GGUF Q4_K_M | 6 | 43 |  | 818 |
| Qwen3.5 9B | MLX 8-bit | 10 | 31 ‡ |  |  |
| Qwen3.6 27B | GGUF Q4_K_M | 16 | 15 |  | 248 |
| Qwen3.6 27B | GGUF UD-Q4_K_XL | 18 | 13 |  | 225 |
| Qwen3.6 27B | GGUF Q6_K | 22 | 11 |  | 232 |
| Qwen3.6 27B | GGUF Q8_0 | 29 | 10 |  | 253 |
| Qwen3.6 35B A3B | MLX mxfp4 | 19 | 93 ‡ |  |  |
| Qwen3.6 35B A3B | MLX 4-bit | 20 |  | 68 |  |
| Qwen3.6 35B A3B | GGUF Q4_K_M | 21 | 67 |  | 1,234 |
| Qwen3.6 35B A3B | GGUF MXFP4 | 22 | 55 |  | 1,208 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_M | 22 | 58 | 68 | 1,254 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_XL with MTP | 23 | 59 | 56 | 1,116 |
| Qwen3.6 35B A3B | GGUF UD-Q5_K_M | 26 | 57 |  | 1,179 |
| Qwen3.6 35B A3B | GGUF UD-Q6_K | 29 | 57 |  | 1,349 |
| Qwen3.6 35B A3B | GGUF Q8_0 | 37 | 55 |  | 1,240 |
| Qwen3.8 27B | MLX 4-bit | 16 |  | 17 |  |
| Qwen3.8 27B | MLX oQ4 | 17 |  | 17 |  |
| Qwen3.8 27B | GGUF Q4_K_M | 17 |  | 15 |  |
| Qwen3.8 27B | MLX 5-bit | 19 |  | 15 |  |
| Qwen3.8 27B | GGUF Q5_K_M | 21 | 12 | 11 | 331 |
| Qwen3.8 27B | MLX 6-bit | 23 |  | 13 |  |
| Qwen3.8 27B | GGUF Q6_K | 24 |  | 12 |  |
| Qwen3.8 27B | MLX 8-bit | 30 |  | 10 |  |
| Qwen4 35B A3B | GGUF Q4_K_M | 36 |  | 52 |  |
| Qwen4 35B A3B | MLX oQ6e with MTP | 49 |  | 58 |  |
| Ternary Bonsai 27B | MLX 2-bit | 8 |  | 28 |  |

<!-- results:speed:end -->

All figures are tokens a second. Engine is the runtime on its own, Server is the latest figure through an HTTP server, and Reading is how fast llama.cpp takes in a prompt. ‡ marks my first MLX runs, which saved the speed but not the token count behind it.

- **A bigger file slows some models much more than others.** From 4-bit to 8-bit, Qwen3.6 27B drops from 15 to 10. Qwen3.6 35B A3B, which only uses part of itself for each token, drops from 58 to 55.
- **Ollama was slower on one model.** On April 28 it ran Qwen3.6 35B A3B at 37 and llama.cpp ran the same file at 59. Gemma 4 26B and Qwen3 Coder 30B came out about even. That's one Ollama run per model.

Hemmingway-1 and Ternary Bonsai are modified versions of Qwen models. The rest are original releases. [The results page](docs/RESULTS.md) has the settings, dates and sources behind every table.

## What it does

- **Finds models.** Scans LM Studio's model folder and skips anything that looks incomplete. The check is thorough for MLX. For GGUF it's lighter, so a file that was cut off partway can still get through.
- **Serves them.** `llm serve` picks a backend from the files on disk and starts it on a fixed local port. Family names such as `qwen27` resolve to a preferred build.
- **Repairs `mlx_lm`.** The MLX text server needs four fixes that aren't upstream. They're kept as [patches](patches/mlx_lm/README.md), and the launcher refuses to start `mlx_lm` if one is missing.
- **Scores them.** Tool calls, agent tasks, reasoning, long documents and everyday work, all graded by code. Only the [written answers](#written-answers-graded-by-another-ai-april-and-may) from spring 2026 were judged by another model.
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
llm bench score --model gemma4e4b --v2            # version 2: every thinking level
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
