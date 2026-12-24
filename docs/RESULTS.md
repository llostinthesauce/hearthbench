# Results

Every published result from this repo, measured on one M5 Pro MacBook Pro with 64 GB of memory. It covers stock public releases and plain conversions of them.

`llm results` generates this page from the stored runs. Edit `scripts/results_log.py`, not the page.

## Hearthbench score v1

| Model | Score | Everyday work | Hard problems | Tools and agents | Challenge questions | Basics | Output tok/s | Full run | Tested |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B, MLX 4-bit | **95 ± 6** | 96% | 100% | 96% | 94% | 87% | 33 | 1 h 38 min | Dec 24, 2026 |
| Qwen4 35B A3B, MLX oQ6e with MTP | **86 ± 7** | 98% | 80% | 86% | 67% | 93% | 58 | 46 min | Dec 24, 2026 |
| Qwen3.8 27B, GGUF Q5_K_M | **85 ± 6** | 80% | 100% | 75% | 67% | 100% | 11 | 6 h 46 min | Dec 24, 2026 |
| Gemma 4 12B, GGUF QAT Q4_0 | **80 ± 7** | 85% | 80% | 78% | 67% | 88% | 28 | 4 h 25 min | Dec 24, 2026 |
| Gemma 4 E4B, MLX 4-bit | **62 ± 8** | 72% | 33% | 73% | 50% | 91% | 41 | 1 h 19 min | Dec 23, 2026 |

100 means full marks on 174 fixed tasks: everyday work 25%, hard problems 25%, tools and agents 20%, challenge questions 15%, basics 15%. The ± is a rough 95% range that comes from having so few tasks, so treat scores whose ranges overlap as a tie. Speed doesn't count towards the score. [How it works](SCORE.md).

How each run went. A reply cut off by the 32,768-token limit counts as wrong, and so does a request the server refuses twice. "Wrong format" counts right answers that kept their credit despite missing the requested format.

| Model | Build | Runtime | Thinking | Context | Tested | Score | Cut off | Refused | Wrong format | Median task | Tokens written | Output tok/s | First token |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | MLX 4-bit | oMLX 0.8.7 | XHigh | 256K | Dec 24, 2026 | 95 ± 6 | 0 | 0 | 0 | 16.5 s | 261,671 | 33.3 | 2.46 s |
| Qwen4 35B A3B | MLX oQ6e with MTP | oMLX 0.8.7 | XHigh | 192K | Dec 24, 2026 | 86 ± 7 | 0 | 0 | 13 | 5.2 s | 225,232 | 58.2 | 0.75 s |
| Qwen3.8 27B | GGUF Q5_K_M | llama.cpp 1.1.1 | XHigh | 256K | Dec 24, 2026 | 85 ± 6 | 2 | 0 | 2 | 37.6 s | 300,746 | 11.3 | 3.16 s |
| Gemma 4 12B | GGUF QAT Q4_0 | llama.cpp 1.1.1 | on | 256K | Dec 24, 2026 | 80 ± 7 | 2 | 0 | 37 | 26.5 s | 410,768 | 27.7 | 1.42 s |
| Gemma 4 E4B | MLX 4-bit | mlx_vlm 0.8.4 | on | 64K | Dec 23, 2026 | 62 ± 8 | 0 | 0 | 23 | 14.7 s | 222,278 | 41.2 | 0.36 s |

Every part, with its weight:

| Part | Weight | Muse Glimmer 1.5 30B, MLX 4-bit | Qwen4 35B A3B, MLX oQ6e with MTP | Qwen3.8 27B, GGUF Q5_K_M | Gemma 4 12B, GGUF QAT Q4_0 | Gemma 4 E4B, MLX 4-bit |
|---|---:|---:|---:|---:|---:|---:|
| Everyday work | 25 | 96% | 98% | 80% | 85% | 72% |
| Hard problems | 25 | 15/15 | 12/15 | 15/15 | 12/15 | 5/15 |
| Agent tasks | 7 | 7/8 | 6/8 | 7/8 | 3/8 | 3/8 |
| Tool workflows | 5 | 5/5 | 4/5 | 1/5 | 5/5 | 5/5 |
| Tool calls | 3 | 23/23 | 23/23 | 22/23 | 23/23 | 20/23 |
| Same questions, no tools | 3 | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 |
| Call format | 2 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| Challenge questions | 15 | 17/18 | 12/18 | 12/18 | 12/18 | 9/18 |
| Reasoning | 3 | 14/14 | 14/14 | 14/14 | 14/14 | 13/14 |
| Grounding | 3 | 12/12 | 8/12 | 12/12 | 11/12 | 10/12 |
| Long context | 3 | 6/6 | 6/6 | 6/6 | 6/6 | 5/6 |
| Instructions | 2 | 12/12 | 12/12 | 12/12 | 12/12 | 11/12 |
| Find a fact | 2 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| Same answer twice | 2 | 0/4 | 4/4 | 4/4 | 1/4 | 4/4 |

## Recent models

These runs came before the score, so none of them count towards it.

| Model | Everyday work | Hard problems | Challenge questions | Output tok/s | First answer | Weights | Tested |
|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B, MLX 4-bit | 100% | 14/15 | 17/18 | 18 | 183 s | 20 GB | Dec 19, 2026 |
| Qwen4 35B A3B, MLX oQ6e with MTP | 98% | 11/15 | 14/18 | 71 | 57 s | 49 GB | Dec 19, 2026 |
| NemoChonk Nano 95B A7B Preview, MLX oQ3e with MTP | 96% | 12/15 | 5/6 | 49 | 148 s | 50 GB | Dec 19, 2026 |
| Qwen3.8 27B, GGUF Q5_K_M | 95% | not run | 8/11 | 12 | 113 s | 21 GB | Dec 19, 2026 |

- **Everyday work** is a score over 15 tasks. **Hard problems** and **challenge questions** are counts of right answers, and the challenge total depends on how many rounds a model has done.
- **Output tok/s** and **first answer** come from one long reply to a 1,000-token prompt with reasoning at its highest setting. First answer is the wait while the model reasons.
- Qwen4 35B A3B scored 97% and 98% on two runs of the same everyday tasks, so treat gaps of a few points as ties.

## Reading the tables

- A row is one build on one runtime with one thinking setting. Change any of those and the numbers move.
- Tables group runs that can be compared. Settings, runtimes and tasks changed a lot during 2026, so numbers from different tables or dates usually can't be.
- Code does all the grading. No model judges another.
- MTP builds carry a small extra head that drafts tokens ahead to speed up output.
- An unfinished run shows how far it got and no score. A server that failed to start isn't a result.

## Everyday work

Fifteen tasks in six equally weighted groups: code review, reconciling data, judging evidence, changing requirements, tool workflows and small projects run through the Pi coding agent. The score is the share of named checks passed. "All checks" counts tasks with nothing missed, including the requested format. [How it works](BENCHMARKS.md#everyday-work).

### Dec 18, 2026 to Dec 19, 2026, seed 20261212

| Model | Build | Runtime | Thinking | Tested | Finished | Score | All checks | Median task | Total time |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | oMLX 0.8.7 | High | Dec 18, 2026 | 15/15 | 100.0% | 15/15 | 13.5 s | 4m 40s |
| Qwen4 35B A3B | MLX oQ6e with MTP | oMLX 0.8.7 | XHigh | Dec 18, 2026 | 15/15 | 97.3% | 12/15 | 11.0 s | 4m 07s |
| Muse Glimmer 1.5 30B | MLX 4-bit | oMLX 0.8.7 | XHigh | Dec 19, 2026 | 15/15 | 100.0% | 15/15 | 88.0 s | 24m 11s |
| Qwen4 35B A3B | MLX oQ6e with MTP | oMLX 0.8.7 | XHigh | Dec 19, 2026 | 15/15 | 98.3% | 11/15 | 12.6 s | 3m 52s |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | oMLX 0.8.7 | Max | Dec 19, 2026 | 15/15 | 96.2% | 13/15 | 23.9 s | 8m 49s |
| Qwen3.8 27B | GGUF Q5_K_M | llama.cpp 1.1.1 | XHigh | Dec 19, 2026 | 15/15 | 94.6% | 10/15 | 64.1 s | 34m 53s |
| Qwen3.8 27B | GGUF Q5_K_M | llama.cpp 1.1.1 | server default | Dec 19, 2026 | 9/15 | partial | — | — | — |

By group, using each build's latest run. The last column is the gap to the top score with a 95% range from resampling the tasks. A range that includes zero means the gap could be chance.

| Model | Build | Code review | Data | Evidence | Changing requirements | Tool workflows | Pi projects | Gap in points |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | MLX 4-bit | 100% | 100% | 100% | 100% | 100% | 100% | — |
| Qwen4 35B A3B | MLX oQ6e with MTP | 90% | 100% | 100% | 100% | 100% | 100% | -1.7 (-3.3 to +0.0) |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | 100% | 100% | 88% | 100% | 100% | 90% | -3.8 (-7.5 to +0.0) |
| Qwen3.8 27B | GGUF Q5_K_M | 100% | 100% | 88% | 100% | 80% | 100% | -5.4 (-12.1 to +0.0) |

### Dec 11, 2026, seed 20261212, earlier version of the tasks

| Model | Build | Runtime | Thinking | Tested | Finished | Score | All checks | Median task | Total time |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Qwen4 35B A3B | MLX oQ6e with MTP | oMLX 0.8.5 | XHigh | Dec 11, 2026 | 15/15 | 98.3% | 11/15 | 11.0 s | 3m 31s |
| Qwen4 35B A3B | GGUF Q4_K_M | llama.cpp 1.1.1 | XHigh | Dec 11, 2026 | 15/15 | 98.3% | 11/15 | 13.0 s | 4m 51s |

### Dec 11, 2026, seed 20261213

| Model | Build | Runtime | Thinking | Tested | Finished | Score | All checks | Median task | Total time |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Qwen4 35B A3B | GGUF Q4_K_M | llama.cpp 1.1.1 | XHigh | Dec 11, 2026 | 15/15 | 100.0% | 12/15 | 14.5 s | 4m 58s |
| Qwen4 35B A3B | MLX oQ6e with MTP | oMLX 0.8.5 | XHigh | Dec 11, 2026 | 15/15 | 95.0% | 10/15 | 9.5 s | 3m 17s |

The grader looks for specific statements in prose, so it can miss a correct answer that is worded differently. This page grades the saved answers again with the current checks, so a score here can differ from the one printed when the run finished. I corrected the checks on December 23, after finding they had failed many right answers. As a test, I compared them with a review of the December 11 answers that another AI model did at the time. The old checks agreed with it on 108 of 136 verdicts and the corrected ones on 134.

## Challenge questions

Each round asks one public question or simulated workflow from six categories. "Right" accepts a correct answer inside a single Markdown wrapper. For the two workflows it means every required step and value was right, whatever text surrounds them. "Exact" also needs the format the question asked for. A reply cut off by the token limit counts as not right. A request that failed isn't counted. [Sources and rules](BENCHMARKS.md#challenge-samples).

| Model | Build | Runtime | Thinking | Tested | Round 1 | Round 2 | Round 3 | Right | Exact | Cut off | Request failed |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | MLX 4-bit | oMLX 0.8.7 | XHigh | Dec 19, 2026 | 6/6 | 6/6 | 5/6 | 17/18 | 17/18 | 0 | 0 |
| Qwen4 35B A3B | MLX oQ6e with MTP | oMLX 0.8.7 | XHigh | Dec 19, 2026 | 6/6 | 3/6 | 5/6 | 14/18 | 7/18 | 0 | 0 |
| Qwen3.8 27B | GGUF Q5_K_M | llama.cpp 1.1.1 | XHigh | Dec 19, 2026 | not run | 4/5 | 4/6 | 8/11 | 8/11 | 0 | 1 |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | oMLX 0.8.7 | Max | Dec 19, 2026 | 5/6 | not run | not run | 5/6 | 5/6 | 1 | 0 |

Right answers by category:

| Model | Build | AIME 2025 math | MMLU-Pro | Code tracing | One-line repair | Ledger workflow | Server workflow |
|---|---|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | MLX 4-bit | 3/3 | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 |
| Qwen4 35B A3B | MLX oQ6e with MTP | 2/3 | 2/3 | 2/3 | 2/3 | 3/3 | 3/3 |
| Qwen3.8 27B | GGUF Q5_K_M | 1/2 | 2/2 | 2/2 | 1/1 | 2/2 | 0/2 |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | 1/1 | 1/1 | 1/1 | 0/1 | 1/1 | 1/1 |

These are small samples of public sets, not official leaderboard scores. Compare totals only between builds that did the same rounds.

## Hard problems

One pass over 15 problems with checkable answers: four agent tasks in a simulated repository, three finite state machines, four counting or probability questions and four logic puzzles. The puzzles were written for this set and their answers were worked out by enumeration. The same 15 are now part of the [Hearthbench score](SCORE.md).

| Model | Build | Thinking | Tested | Solved | Repository tasks | State machines | Counting and probability | Logic and wording | Cut off | Median task | Total time |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | MLX 4-bit | XHigh | Dec 19, 2026 | 14/15 | 3/4 | 3/3 | 4/4 | 4/4 | 0 | 166 s | 59m 01s |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | Max | Dec 19, 2026 | 12/15 | 2/4 | 3/3 | 3/4 | 4/4 | 1 | 67 s | 25m 07s |
| Qwen4 35B A3B | MLX oQ6e with MTP | XHigh | Dec 19, 2026 | 11/15 | 3/4 | 2/3 | 3/4 | 3/4 | 1 | 33 s | 14m 12s |

These are the automatic grades. Rereading the December 19 answers turned up two slips. One Muse answer marked wrong was right, and one Qwen4 answer marked right had ignored the requested format.

## Focused suites

Small sets that each test one ability. Good builds pass nearly all of them, so they are better at showing what's broken than at ranking. [What each suite checks](BENCHMARKS.md#quality-evals).

### Quick check at full reasoning

A sample of each suite with thinking at its highest setting. The long prompts were about 31,000 tokens. A request that failed isn't counted.

| Model | Build | Thinking | Tested | Tool calls | Agent tasks | Reasoning | Grounding | Long context | Instructions | Find a fact | Same answer twice |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | MLX 4-bit | XHigh | Dec 19, 2026 | 5/5 | 1/2 | 4/4 | 3/3 | 3/3 | 12/12 | 5/5 | yes |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | Max | Dec 19, 2026 | 5/5 | 2/2 | 3/4 | 3/3 | 3/3 | 12/12 | 5/5 | no |
| Qwen3.8 27B | GGUF Q5_K_M | XHigh | Dec 19, 2026 | 5/5 | 1/2 | 3/3 | 3/3 | 3/3 | 12/12 | 5/5 | yes |
| Qwen4 35B A3B | MLX oQ6e with MTP | XHigh | Dec 19, 2026 | 5/5 | 1/2 | 4/4 | 2/3 | 3/3 | 10/12 | 5/5 | yes |

### Full suite

Cases passed outright, with no partial credit. Every row had the same number of cases. A dash means the suite wasn't run.

| Model | Build | Runtime | Thinking | Tested | Tool calls | Agent tasks | Reasoning | Grounding | Long context | Instructions | Find a fact | Same answer twice |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8 27B | GGUF Q5_K_M | llama.cpp | off | Dec 4, 2026 | 23/23 | 24/24 | 40/42 | 11/12 | 6/6 | 12/12 | 15/15 | 12/12 |
| Qwen4 35B A3B | GGUF Q4_K_M | llama.cpp | off | Dec 4, 2026 | 20/23 | 18/24 | 38/42 | 12/12 | 6/6 | 10/12 | 15/15 | 12/12 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_M | llama.cpp | off | Dec 4, 2026 | 21/23 | 18/24 | 42/42 | 10/12 | 6/6 | 12/12 | 15/15 | 12/12 |
| Qwen4 35B A3B | MLX oQ6e with MTP | oMLX | off | Dec 5, 2026 | 21/23 | — | — | 11/12 | 6/6 | 10/12 | 15/15 | 12/12 |

### Tool use

Five cases each. The count is cases passed outright, which needs every step right and a bare JSON report at the end. The percentage gives credit for correct values, including when the report is wrapped in Markdown. The last column asks the same questions with the evidence supplied, so no tools are needed. [Details](BENCHMARKS.md#advanced-tool-use).

| Model | Build | Runtime | Thinking | Tested | Call format | Workflows | Same questions, no tools |
|---|---|---|---|---|---:|---:|---:|
| Qwen3.8 27B | GGUF Q5_K_M | llama.cpp | off | Dec 4, 2026 | 5/5 (100%) | 1/5 (60%) | 3/5 (83%) |
| Qwen3.8 27B | GGUF Q5_K_M | llama.cpp | XHigh | Dec 5, 2026 | 5/5 (100%) | 1/5 (40%) | 5/5 (100%) |
| Qwen4 35B A3B | GGUF Q4_K_M | llama.cpp | off | Dec 4, 2026 | 3/5 (60%) | 1/5 (60%) | 0/5 (100%) |
| Qwen4 35B A3B | GGUF Q4_K_M | llama.cpp | on | Dec 4, 2026 | 5/5 (100%) | 1/5 (60%) | 4/5 (100%) |
| Qwen4 35B A3B | MLX oQ6e with MTP | oMLX | off | Dec 5, 2026 | 4/5 (80%) | 1/5 (60%) | 0/5 (100%) |
| Qwen4 35B A3B | MLX oQ6e with MTP | oMLX | XHigh | Dec 5, 2026 | 5/5 (100%) | 3/5 (100%) | 4/5 (100%) |

### Single checks

One or two suites run on their own, mostly to test a setup. "Same answer twice" counts repeats that matched the first answer exactly.

| Model | Build | Runtime | Thinking | Tested | Passed |
|---|---|---|---|---|---|
| Qwen3.8 27B | MLX oQ4 | mlx_lm | off | Oct 5, 2026 | agent tasks 2/3 |
| Muse Glimmer 30B | GGUF Q4_K_M | llama.cpp | always on | Oct 4, 2026 | agent tasks 1/3 |
| Qwen3.8 27B | GGUF Q4_K_M | llama.cpp | on | Sep 14, 2026 | same answer twice 12/12 |
| Muse Glimmer 30B | GGUF Q4_K_M | llama.cpp | always on | Sep 14, 2026 | same answer twice 6/12 |
| Qwen3.8 27B | MLX 4-bit | mlx_lm | on | Sep 14, 2026 | same answer twice 12/12 |
| Qwen3.8 27B | MLX 8-bit | mlx_lm | on | Sep 14, 2026 | same answer twice 12/12 |
| Qwen3.8 27B | GGUF Q4_K_M | llama.cpp | not recorded | Sep 13, 2026 | same answer twice 6/6 (6 more gave no answer) |
| Muse Glimmer 30B | GGUF Q4_K_M | llama.cpp | always on | Sep 13, 2026 | same answer twice 2/6 (6 more gave no answer) |
| Muse Glimmer 30B | MLX 4-bit | mlx_vlm | always on | Aug 13, 2026 | instructions 12/12, same answer twice 12/12 |
| Qwen3.6 35B A3B | MLX 4-bit | mlx_lm | not recorded | Aug 13, 2026 | instructions 12/12, same answer twice 6/6 (6 more gave no answer) |
| Qwen3.6 35B A3B | MLX 4-bit | mlx_lm | not recorded | Aug 13, 2026 | same answer twice 12/12 |
| Gemma 4 E4B | MLX 4-bit | mlx_vlm | not recorded | Jul 28, 2026 | find a fact 15/15 |
| Gemma 4 E4B | MLX 4-bit | mlx_lm | not recorded | Jul 28, 2026 | instructions 3/4 |
| Gemma 4 26B A4B | GGUF QAT UD-Q4_K_XL | llama.cpp | not recorded | Jul 28, 2026 | instructions 2/2 (2 more gave no answer) |

## Qwen3.8 27B at different precisions

Nine builds of one model, tested in September 2026 with thinking off, to see what lower precision costs. Almost everything passed, so the averages barely separate them. Method, speeds and conclusions are in [the study](QWEN38_SHOWDOWN.md#results).

| Model | Build | Tool calls | Agent tasks | Reasoning | Grounding | Long context | Instructions | Find a fact | Same answer twice | Average |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8 27B | GGUF Q4_K_M (bartowski) | 1.00 | 1.00 | 0.95 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 0.984 |
| Qwen3.8 27B | GGUF Q5_K_M | 1.00 | 1.00 | 0.98 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 0.987 |
| Qwen3.8 27B | GGUF Q6_K | 1.00 | 1.00 | 0.95 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 0.984 |
| Qwen3.8 27B | GGUF Q4_K_M (lmstudio-community) | 1.00 | 0.80 | 0.95 | 0.92 | 1.00 | 0.83 | 1.00 | 1.00 | 0.938 |
| Qwen3.8 27B | MLX 4-bit | 1.00 | 1.00 | 0.95 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 0.984 |
| Qwen3.8 27B | MLX 5-bit | 1.00 | 1.00 | 0.98 | 0.92 | 1.00 | 0.92 | 1.00 | 1.00 | 0.976 |
| Qwen3.8 27B | MLX 6-bit | 1.00 | 1.00 | 0.98 | 0.92 | 1.00 | 1.00 | — | 1.00 | partial (7 of 8) |
| Qwen3.8 27B | MLX 8-bit | 1.00 | 0.80 | 0.95 | 0.92 | — | 1.00 | — | 1.00 | partial (6 of 8) |
| Qwen3.8 27B | MLX oQ4 | 1.00 | 1.00 | 0.98 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 0.987 |

## Speed

Tokens per second depend on the runtime, the prompt and what counts as a token, so compare within a table and not between them.

### Long answers at full reasoning

One request per row, up to 8,192 generated tokens or 480 seconds. The rate includes reasoning. "First answer" is how long you wait before the reasoning ends and the reply starts.

| Model | Build | Thinking | Tested | Prompt tokens | Output tok/s | First token | First answer | Ended |
|---|---|---|---|---:|---:|---:|---:|---:|
| Qwen4 35B A3B | MLX oQ6e with MTP | XHigh | Dec 19, 2026 | 1,024 | 71.3 | 0.6 s | 57 s | hit the token limit |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | Max | Dec 19, 2026 | 1,024 | 49.0 | 0.9 s | 148 s | hit the token limit |
| Muse Glimmer 1.5 30B | MLX 4-bit | XHigh | Dec 19, 2026 | 1,024 | 17.6 | 2.4 s | 183 s | finished |
| Qwen3.8 27B | GGUF Q5_K_M | XHigh | Dec 19, 2026 | 1,024 | 11.6 | 3.2 s | 113 s | timed out |
| Qwen4 35B A3B | MLX oQ6e with MTP | XHigh | Dec 19, 2026 | 8,192 | 71.6 | 3.4 s | 61 s | hit the token limit |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | Max | Dec 19, 2026 | 8,192 | 47.7 | 6.3 s | 106 s | finished |
| Muse Glimmer 1.5 30B | MLX 4-bit | XHigh | Dec 19, 2026 | 8,192 | 17.5 | 16.1 s | 120 s | finished |
| Qwen3.8 27B | GGUF Q5_K_M | XHigh | Dec 19, 2026 | 8,192 | 11.5 | 24.5 s | 178 s | timed out |

### By prompt length

Output speed and time to first token for prompts the server hadn't seen before. Each figure is the median of one or two requests.

| Model | Build | Runtime | Thinking | Tested | 1K tok/s | 8K tok/s | 32K tok/s | 1K wait | 8K wait | 32K wait |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 35B A3B | GGUF Q4_K_M | llama.cpp | XHigh | Dec 11, 2026 | 52.0 | — | — | 1.1 s | — | — |
| Qwen4 35B A3B | GGUF Q4_K_M | llama.cpp | off | Dec 5, 2026 | 42.1 | 40.1 | 41.0 | 1.3 s | 11.4 s | 43.7 s |
| Qwen4 35B A3B | MLX oQ6e with MTP | oMLX | off | Dec 5, 2026 | 50.5 | 44.1 | 41.4 | 1.0 s | 5.2 s | 19.5 s |
| Qwen3.8 27B | MLX 4-bit | oMLX | off | Sep 5, 2026 | 16.7 | 16.0 | 14.0 | 2.5 s | 57.6 s | 244.1 s |
| Qwen3.8 27B | MLX 8-bit | oMLX | off | Sep 5, 2026 | 8.4 | 8.1 | — | 3.9 s | 22.5 s | — |

On September 5 the MLX 4-bit build of Qwen3.8 waited about three times as long at 8K and 32K as the same files did under mlx_lm two weeks later. I don't know why.

### Short prompts, every build

About 1,000 generated tokens, one request at a time, Apr 23, 2026 to Dec 4, 2026. "Engine" calls the runtime directly (`llama-bench` for GGUF). "Server" goes through the HTTP API with a prompt of about 100 tokens, which is closer to daily use. Figures are medians, with the lowest and highest in brackets after three or more runs. Most of these runs didn't record the thinking setting.

| Model | Build | Runtime | Last tested | Engine tok/s | Server tok/s | First token | Runs |
|---|---|---|---|---:|---:|---:|---:|
| Gemma 4 12B | GGUF QAT Q4_0 | llama.cpp | Nov 13, 2026 | 32.9 | 31.6 | 0.38 s | 2 |
| Gemma 4 26B A4B | GGUF QAT UD-Q4_K_XL | llama.cpp | Jun 13, 2026 | 84.5 | 74.5 | 0.05 s | 2 |
| Gemma 4 26B A4B | GGUF UD-Q4_K_M | llama.cpp | May 8, 2026 | 58.7 (49.3–60.6) | — | — | 15 |
| Gemma 4 26B A4B | GGUF UD-Q6_K | llama.cpp | May 6, 2026 | 54.6 (53.0–55.8) | — | — | 5 |
| Gemma 4 26B A4B | MLX 4-bit | mlx_lm | May 8, 2026 | 78.2 | 62.7 (60.1–63.1) | 0.50 s | 5 |
| Gemma 4 26B A4B | MLX 4-bit | mlx_vlm | Jun 5, 2026 | — | 76.3 | 0.39 s | 1 |
| Gemma 4 31B | GGUF Q4_K_M | llama.cpp | May 9, 2026 | 13.8 (13.0–14.0) | — | — | 5 |
| Gemma 4 31B | GGUF Q6_K | llama.cpp | May 6, 2026 | 10.5 | — | — | 1 |
| Gemma 4 31B | MLX 4-bit | mlx_lm | Jun 13, 2026 | 9.3 | 8.6 | 1.44 s | 2 |
| Gemma 4 31B | MLX 4-bit | mlx_vlm | Jun 5, 2026 | — | 9.6 | 0.93 s | 1 |
| Gemma 4 31B base | MLX 4-bit | mlx_lm | May 8, 2026 | — | 13.9 | 0.91 s | 2 |
| Gemma 4 E4B | MLX 4-bit | mlx_vlm | Nov 13, 2026 | — | 52.2 | 0.19 s | 2 |
| Granite 4.0 H Tiny | GGUF Q4_K_M | llama.cpp | May 8, 2026 | 108.2 (100.3–109.1) | — | — | 9 |
| Granite 4.0 H Tiny | GGUF Q6_K | llama.cpp | May 6, 2026 | 98.5 | — | — | 1 |
| Granite 4.0 H Tiny | MLX 4-bit | mlx_lm | May 8, 2026 | 163.8 | 101.8 | 0.17 s | 4 |
| Muse Glimmer 30B | GGUF Q4_K_M | llama.cpp | Nov 13, 2026 | 15.7 | 16.4 | 0.91 s | 3 |
| Muse Glimmer 30B | MLX 4-bit | mlx_vlm | Aug 13, 2026 | — | 17.0 | 0.99 s | 1 |
| Qwen3.5 27B | MLX 4-bit | mlx_lm | Jun 13, 2026 | 17.9 (16.9–18.2) | 15.6 (15.5–16.4) | 0.80 s | 6 |
| Qwen3.5 27B | MLX 4-bit | mlx_vlm | Jun 5, 2026 | — | 17.9 | 0.63 s | 1 |
| Qwen3.5 35B A3B | MLX 4-bit | mlx_lm | May 8, 2026 | 102.0 | 65.6 (62.1–67.8) | 0.53 s | 8 |
| Qwen3.5 35B A3B | MLX 4-bit | mlx_vlm | Jun 5, 2026 | — | 99.3 | 0.54 s | 1 |
| Qwen3.5 35B A3B | MLX 6-bit | mlx_lm | Jun 13, 2026 | 62.3 | 37.1 | 0.77 s | 2 |
| Qwen3.6 27B | GGUF Q4_K_M | llama.cpp | May 8, 2026 | 14.5 (13.9–15.1) | — | — | 12 |
| Qwen3.6 27B | GGUF Q6_K | llama.cpp | May 7, 2026 | 11.4 (10.4–11.9) | — | — | 6 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_M | llama.cpp | Dec 4, 2026 | 58.4 (40.8–60.1) | 68.4 | 0.17 s | 24 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_XL with MTP | llama.cpp | Jun 13, 2026 | 59.3 | 56.2 | 0.19 s | 2 |
| Qwen3.6 35B A3B | GGUF UD-Q6_K | llama.cpp | May 7, 2026 | 57.4 (52.3–57.6) | — | — | 6 |
| Qwen3.6 35B A3B | MLX 4-bit | mlx_lm | Aug 13, 2026 | — | 68.5 | 0.64 s | 1 |
| Qwen3.8 27B | GGUF Q4_K_M | llama.cpp | Sep 14, 2026 | — | 15.3 | 0.73 s | 1 |
| Qwen3.8 27B | GGUF Q5_K_M | llama.cpp | Dec 4, 2026 | 12.5 | 13.0 | 0.56 s | 3 |
| Qwen3.8 27B | MLX 4-bit | mlx_lm | Sep 14, 2026 | — | 16.6 | 3.43 s | 2 |
| Qwen3.8 27B | MLX 8-bit | mlx_lm | Sep 14, 2026 | — | 9.3 | 5.35 s | 2 |
| Qwen3.8 27B | MLX oQ4 | mlx_vlm | Nov 13, 2026 | — | 16.9 | 0.69 s | 1 |
| Qwen4 35B A3B | GGUF Q4_K_M | llama.cpp | Dec 4, 2026 | — | 61.7 | 0.21 s | 2 |

## Builds tested

| Model | Build | Weights | Source | First tested | Last tested |
|---|---|---|---|---|---|
| Gemma 4 12B | GGUF QAT Q4_0 | 7.0 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/gemma-4-12B-it-QAT-GGUF) | Nov 13, 2026 | Dec 24, 2026 |
| Gemma 4 26B A4B | GGUF QAT UD-Q4_K_XL | 14.2 GB | [unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) | Jun 13, 2026 | Jul 28, 2026 |
| Gemma 4 26B A4B | GGUF UD-Q4_K_M | 16.9 GB | [unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | Apr 27, 2026 | May 8, 2026 |
| Gemma 4 26B A4B | GGUF UD-Q6_K | 23.2 GB | [unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | Apr 27, 2026 | May 6, 2026 |
| Gemma 4 26B A4B | MLX 4-bit | 15.3 GB | [mlx-community](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) | May 6, 2026 | Jun 5, 2026 |
| Gemma 4 31B | GGUF Q4_K_M | 18.3 GB | [unsloth](https://huggingface.co/unsloth/gemma-4-31b-it-GGUF) | Apr 23, 2026 | May 9, 2026 |
| Gemma 4 31B | GGUF Q6_K | 25.2 GB | [unsloth](https://huggingface.co/unsloth/gemma-4-31b-it-GGUF) | May 6, 2026 | May 6, 2026 |
| Gemma 4 31B | MLX 4-bit | 18.4 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/gemma-4-31B-it-MLX-4bit) | Jun 5, 2026 | Jun 13, 2026 |
| Gemma 4 31B base | MLX 4-bit | 18.4 GB | [mlx-community](https://huggingface.co/mlx-community/gemma-4-31b-4bit) | May 6, 2026 | May 8, 2026 |
| Gemma 4 E4B | MLX 4-bit | 6.8 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/gemma-4-E4B-it-MLX-4bit) | Jun 5, 2026 | Dec 23, 2026 |
| Granite 4.0 H Tiny | GGUF Q4_K_M | 4.2 GB | [ibm-granite](https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF) | Apr 27, 2026 | May 8, 2026 |
| Granite 4.0 H Tiny | GGUF Q6_K | 5.7 GB | [ibm-granite](https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF) | May 6, 2026 | May 6, 2026 |
| Granite 4.0 H Tiny | MLX 4-bit | 3.9 GB | [mlx-community](https://huggingface.co/mlx-community/granite-4.0-h-tiny-4bit) | May 6, 2026 | May 8, 2026 |
| Muse Glimmer 1.5 30B | MLX 4-bit | 19.5 GB | [mlx-community](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit) | Dec 19, 2026 | Dec 24, 2026 |
| Muse Glimmer 30B | GGUF Q4_K_M | 16.8 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Muse-Glimmer-30B-GGUF) | Sep 13, 2026 | Nov 13, 2026 |
| Muse Glimmer 30B | MLX 4-bit | 19.4 GB | [mlx-community](https://huggingface.co/mlx-community/Muse-Glimmer-30B-4bit) | Aug 13, 2026 | Aug 13, 2026 |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | 50.0 GB | [mlx-community](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp) | Dec 18, 2026 | Dec 19, 2026 |
| Qwen3.5 27B | MLX 4-bit | 16.1 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen3.5-27B-4bit) | May 6, 2026 | Jun 13, 2026 |
| Qwen3.5 35B A3B | MLX 4-bit | 20.4 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen3.5-35B-A3B-4bit) | May 6, 2026 | Jun 5, 2026 |
| Qwen3.5 35B A3B | MLX 6-bit | 29.1 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen3.5-35B-A3B-6bit) | Jun 13, 2026 | Jun 13, 2026 |
| Qwen3.6 27B | GGUF Q4_K_M | 16.5 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.6-27B-GGUF) | Apr 30, 2026 | May 8, 2026 |
| Qwen3.6 27B | GGUF Q6_K | 22.1 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.6-27B-GGUF) | Apr 27, 2026 | May 7, 2026 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_M | 22.1 GB | [unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | Apr 23, 2026 | Dec 4, 2026 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_XL with MTP | 22.9 GB | [unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) | Jun 13, 2026 | Jun 13, 2026 |
| Qwen3.6 35B A3B | GGUF UD-Q6_K | 29.3 GB | [unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | Apr 27, 2026 | May 7, 2026 |
| Qwen3.6 35B A3B | MLX 4-bit | 20.4 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) | Aug 13, 2026 | Aug 13, 2026 |
| Qwen3.8 27B | GGUF Q4_K_M | 17.4 GB | [bartowski](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF), [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF) | Sep 13, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | GGUF Q5_K_M | 20.9 GB | [bartowski](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) | Sep 19, 2026 | Dec 24, 2026 |
| Qwen3.8 27B | GGUF Q6_K | 23.9 GB | [bartowski](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) | Sep 19, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | MLX 4-bit | 16.1 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-4bit) | Sep 5, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | MLX 5-bit | 19.4 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-5bit) | Sep 19, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | MLX 6-bit | 22.8 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-6bit) | Sep 19, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | MLX 8-bit | 29.5 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-8bit) | Sep 5, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | MLX oQ4 | 16.7 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen3.8-27B-oQ4) | Sep 19, 2026 | Nov 13, 2026 |
| Qwen4 35B A3B | GGUF Q4_K_M | 36.0 GB | [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | Dec 4, 2026 | Dec 11, 2026 |
| Qwen4 35B A3B | MLX oQ6e with MTP | 48.7 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp) | Dec 5, 2026 | Dec 24, 2026 |

## What isn't here

- **llama.cpp server speeds from May 2026.** Every model read about 58 tok/s, whatever its size, so the server was probably still running a single model. The direct engine speeds from that month are fine.
- **MLX speeds from April 2026.** The token counts behind them weren't recorded, and some are impossible.
- **Speeds estimated from word counts.** They can be far off.
- **Written answers scored by a cloud model in spring 2026.** That breaks the rule that code does the grading.
- **Experiments with cache settings, speculative decoding and parallel requests.** They compare settings rather than models.
