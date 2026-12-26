# Results

Every published result from this repo, measured on one M5 Pro MacBook Pro with 64 GB of memory.

`llm results` generates this page from the stored runs. Edit `scripts/results_log.py`, not the page.

## Every model and build

23 models in 53 builds. The two scores are out of 100 and come from different tests, so compare them down a column, not across. V2 shows a model's best thinking level. Everyday to Basics are the parts of version 1.

| Model | Build | V2 | V1 | Everyday | Hard | Tools | Challenge | Basics | Tok/s | GB | Last tested |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | MLX 4-bit | **97** | **95** | 96% | 100% | 96% | 94% | 87% | 33 | 20 | Dec 25, 2026 |
| Qwen3.8 27B | GGUF Q5_K_M | **88** | **85** | 80% | 100% | 75% | 67% | 100% | 11 | 21 | Dec 25, 2026 |
| Qwen3.8 27B | MLX oQ4 |  |  |  |  |  |  | 99% † | 17 | 17 | Nov 13, 2026 |
| Qwen3.8 27B | MLX 4-bit |  |  |  |  |  |  | 98% † | 16 | 16 | Sep 19, 2026 |
| Qwen3.8 27B | GGUF Q4_K_M |  |  |  |  |  |  | 94% † | 15 | 17 | Sep 19, 2026 |
| Qwen3.8 27B | MLX 8-bit |  |  |  |  |  |  | 94% † | 9 | 30 | Sep 19, 2026 |
| Qwen3.8 27B | GGUF Q6_K |  |  |  |  |  |  | 98% † |  | 24 | Sep 19, 2026 |
| Qwen3.8 27B | MLX 5-bit |  |  |  |  |  |  | 98% † |  | 19 | Sep 19, 2026 |
| Qwen3.8 27B | MLX 6-bit |  |  |  |  |  |  | 98% † |  | 23 | Sep 19, 2026 |
| Qwen4 35B A3B | MLX oQ6e with MTP | **88** | **86** | 98% | 80% | 86% | 67% | 93% | 58 | 49 | Dec 24, 2026 |
| Qwen4 35B A3B | GGUF Q4_K_M |  |  | 100% † |  |  |  | 95% † | 52 | 36 | Dec 11, 2026 |
| Gemma 4 12B | GGUF QAT Q4_0 | **67** | **80** | 85% | 80% | 78% | 67% | 88% | 28 | 7 | Dec 24, 2026 |
| Gemma 4 12B | MLX 8-bit |  |  |  |  |  |  |  | 21 | 13 | Jun 5, 2026 |
| Gemma 4 E4B | MLX 4-bit | **38** | **62** | 72% | 33% | 73% | 50% | 91% | 41 | 7 | Dec 24, 2026 |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP |  |  | 96% † | 80% † |  | 83% † |  | 49 | 50 | Dec 19, 2026 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_M |  |  |  |  |  |  | 96% † | 68 | 22 | Dec 4, 2026 |
| Qwen3.6 35B A3B | MLX 4-bit |  |  |  |  |  |  |  | 68 | 20 | Aug 13, 2026 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_XL with MTP |  |  |  |  |  |  |  | 56 | 23 | Jun 13, 2026 |
| Qwen3.6 35B A3B | GGUF UD-Q6_K |  |  |  |  |  |  |  | 56 * | 29 | May 7, 2026 |
| Qwen3.6 35B A3B | GGUF MXFP4 |  |  |  |  |  |  |  | 55 * | 22 | May 4, 2026 |
| Qwen3.6 35B A3B | GGUF Q8_0 |  |  |  |  |  |  |  | 55 * | 37 | Apr 23, 2026 |
| Granite 4.0 H Tiny | GGUF Q4_K_M |  |  |  |  |  |  |  | 105 * | 4 | May 8, 2026 |
| Granite 4.0 H Tiny | MLX 4-bit |  |  |  |  |  |  |  | 102 | 4 | May 8, 2026 |
| Granite 4.0 H Tiny | GGUF Q6_K |  |  |  |  |  |  |  | 99 * | 6 | May 6, 2026 |
| Qwen3.5 35B A3B | MLX 4-bit |  |  |  |  |  |  |  | 99 | 20 | Jun 5, 2026 |
| Qwen3.5 35B A3B | MLX 6-bit |  |  |  |  |  |  |  | 37 | 29 | Jun 13, 2026 |
| Qwen3 Coder 30B A3B | GGUF UD-Q4_K_XL |  |  |  |  |  |  |  | 82 * | 18 | May 1, 2026 |
| Gemma 4 26B A4B | MLX 4-bit |  |  |  |  |  |  |  | 76 | 15 | Jun 5, 2026 |
| Gemma 4 26B A4B | GGUF QAT UD-Q4_K_XL |  |  |  |  |  |  |  | 75 | 14 | Jun 13, 2026 |
| Gemma 4 26B A4B | MLX QAT 6-bit |  |  |  |  |  |  |  | 59 | 22 | Nov 13, 2026 |
| Gemma 4 26B A4B | GGUF UD-Q4_K_M |  |  |  |  |  |  |  | 59 * | 17 | May 8, 2026 |
| Gemma 4 26B A4B | GGUF UD-Q6_K |  |  |  |  |  |  |  | 54 * | 23 | May 6, 2026 |
| Qwen3 Coder Next | GGUF Q4_K_M |  |  |  |  |  |  |  | 56 * | 48 | Apr 23, 2026 |
| Qwen3 Coder Next | GGUF UD-IQ3_S |  |  |  |  |  |  |  | 54 * | 30 | Apr 23, 2026 |
| Qwen3 Coder Next | GGUF UD-IQ4_XS |  |  |  |  |  |  |  | 50 * | 38 | Apr 27, 2026 |
| Qwen3 Coder Next | GGUF UD-Q4_K_XL |  |  |  |  |  |  |  | 47 * | 50 | Apr 23, 2026 |
| Qwen3.5 9B | GGUF Q4_K_M |  |  |  |  |  |  |  | 44 * | 6 | May 4, 2026 |
| Granite 4.1 8B | GGUF Q6_K (imatrix) |  |  |  |  |  |  |  | 34 * | 7 | Apr 27, 2026 |
| Ternary Bonsai 27B | MLX 2-bit |  |  |  |  |  |  |  | 28 | 8 | Sep 14, 2026 |
| Devstral Small 2 24B | GGUF UD-Q4_K_XL |  |  |  |  |  |  |  | 17 * | 14 | Apr 27, 2026 |
| Muse Glimmer 30B | MLX 4-bit |  |  |  |  |  |  |  | 17 | 19 | Aug 13, 2026 |
| Muse Glimmer 30B | GGUF Q4_K_M |  |  |  |  |  |  |  | 16 | 17 | Nov 13, 2026 |
| Qwen3.5 27B | MLX 4-bit |  |  |  |  |  |  |  | 15 | 16 | Jun 13, 2026 |
| Qwen3.5 27B Claude Distill | GGUF Q4_K_M (imatrix) |  |  |  |  |  |  |  | 15 * | 16 | Apr 23, 2026 |
| Qwen3.6 27B | GGUF Q4_K_M |  |  |  |  |  |  |  | 15 * | 16 | May 8, 2026 |
| Qwen3.6 27B | GGUF UD-Q4_K_XL |  |  |  |  |  |  |  | 13 * | 18 | Apr 27, 2026 |
| Qwen3.6 27B | GGUF Q6_K |  |  |  |  |  |  |  | 12 * | 22 | May 7, 2026 |
| Qwen3.6 27B | GGUF Q8_0 |  |  |  |  |  |  |  | 10 * | 29 | Apr 23, 2026 |
| Gemma 4 31B base | MLX 4-bit |  |  |  |  |  |  |  | 14 | 18 | May 8, 2026 |
| Gemma 4 31B | GGUF Q4_K_M |  |  |  |  |  |  |  | 13 * | 18 | May 9, 2026 |
| Gemma 4 31B | GGUF Q6_K |  |  |  |  |  |  |  | 10 * | 25 | May 6, 2026 |
| Gemma 4 31B | MLX 4-bit |  |  |  |  |  |  |  | 9 | 18 | Jun 13, 2026 |
| Hemmingway-1 27B | MLX 6-bit |  |  |  |  |  |  |  | 12 * | 22 | Nov 13, 2026 |

- Blank means that test hasn't been run on that build.
- † An earlier run of the same kind of test, before the scores existed. Treat it as a rough guide.
- \* Speed of the engine on its own, without a server.
- Ternary Bonsai 27B is a modified model: Qwen3.6 27B, rebuilt at 2 bits by Prism ML.
- Qwen3.5 27B Claude Distill is a modified model: Qwen3.5 27B, fine-tuned on Claude Opus 4.6 reasoning.
- Hemmingway-1 27B is a modified model: Qwen3.8 27B, fine-tuned for everyday writing.

## Hearthbench score v2

| Model | Thinking off | Thinking low | Thinking medium | Thinking high | Thinking xhigh | Thinking on | Tested |
|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B, MLX 4-bit | — | 85 ± 8 | 95 ± 6 | 95 ± 7 | **97 ± 7** | — | Dec 25, 2026 |
| Qwen3.8 27B, GGUF Q5_K_M | 65 ± 11 | **88 ± 9** | 86 ± 9 | — | 85 ± 8 | — | Dec 25, 2026 |
| Qwen4 35B A3B, MLX oQ6e with MTP | 32 ± 8 | **88 ± 8** | — | 87 ± 9 | 80 ± 12 | — | Dec 24, 2026 |
| Gemma 4 12B, GGUF QAT Q4_0 | 42 ± 9 | — | — | — | — | **67 ± 14** | Dec 24, 2026 |
| Gemma 4 E4B, MLX 4-bit | 17 ± 8 | — | — | — | — | **38 ± 9** | Dec 24, 2026 |

Twelve kinds of question, asked 3 times each with new numbers, at every thinking level a model has. Every kind is worth the same, and partly right answers earn part of the points. A model's best level is in bold. The ± is a rough 95% range, so treat levels whose ranges overlap as a tie. **Don't compare these with version 1 scores.** It's a different and harder test.

How each level went. Time and tokens cover all the questions at that level. A reply cut off by the 16,384-token limit gets no points.

| Model | Build | Thinking | Runtime | Score | Everyday work | Code | Reasoning | Tools and documents | Cut off | Tokens written | Time |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | MLX 4-bit | Low | oMLX 0.8.7 | 85 ± 8 | 93% | 78% | 56% | 100% | 0 | 47,758 | 23 min |
| Muse Glimmer 1.5 30B | MLX 4-bit | Medium | oMLX 0.8.7 | 95 ± 6 | 89% | 100% | 94% | 97% | 0 | 70,863 | 27 min |
| Muse Glimmer 1.5 30B | MLX 4-bit | High | oMLX 0.8.7 | 95 ± 7 | 95% | 100% | 83% | 97% | 1 | 165,021 | 1 h 19 min |
| Muse Glimmer 1.5 30B | MLX 4-bit | XHigh | oMLX 0.8.7 | 97 ± 7 | 98% | 100% | 83% | 100% | 1 | 195,989 | 1 h 21 min |
| Qwen3.8 27B | GGUF Q5_K_M | Off | llama.cpp 1.1.1 | 65 ± 11 | 70% | 72% | 44% | 66% | 0 | 99,302 | 2 h 23 min |
| Qwen3.8 27B | GGUF Q5_K_M | Low | llama.cpp 1.1.1 | 88 ± 9 | 98% | 83% | 67% | 95% | 3 | 161,680 | 4 h 28 min |
| Qwen3.8 27B | GGUF Q5_K_M | Medium | llama.cpp 1.1.1 | 86 ± 9 | 97% | 100% | 33% | 93% | 2 | 172,245 | 3 h 57 min |
| Qwen3.8 27B | GGUF Q5_K_M | XHigh | llama.cpp 1.1.1 | 85 ± 8 | 96% | 97% | 83% | 59% | 4 | 286,272 | 6 h 20 min |
| Qwen4 35B A3B | MLX oQ6e with MTP | Off | oMLX 0.8.7 | 32 ± 8 | 30% | 28% | 10% | 54% | 1 | 37,504 | 8 min |
| Qwen4 35B A3B | MLX oQ6e with MTP | Low | oMLX 0.8.7 | 88 ± 8 | 90% | 89% | 85% | 88% | 0 | 111,981 | 21 min |
| Qwen4 35B A3B | MLX oQ6e with MTP | High | oMLX 0.8.7 | 87 ± 9 | 97% | 86% | 67% | 90% | 2 | 175,716 | 34 min |
| Qwen4 35B A3B | MLX oQ6e with MTP | XHigh | oMLX 0.8.7 | 80 ± 12 | 95% | 64% | 83% | 76% | 1 | 196,664 | 37 min |
| Gemma 4 12B | GGUF QAT Q4_0 | Off | llama.cpp 1.1.1 | 42 ± 9 | 49% | 33% | 47% | 36% | 1 | 77,537 | 43 min |
| Gemma 4 12B | GGUF QAT Q4_0 | On | llama.cpp 1.1.1 | 67 ± 14 | 77% | 53% | 62% | 70% | 8 | 364,316 | 3 h 28 min |
| Gemma 4 E4B | MLX 4-bit | Off | mlx_vlm 0.8.4 | 17 ± 8 | 23% | 6% | 19% | 17% | 0 | 79,045 | 26 min |
| Gemma 4 E4B | MLX 4-bit | On | mlx_vlm 0.8.4 | 38 ± 9 | 45% | 28% | 32% | 41% | 0 | 187,076 | 1 h 01 min |

Points earned on each kind of question:

| Model | Build | Thinking | Adding up records | Changing plans | What's proven | Exact instructions | Reading code | Finding a bug | State machines | Counting | Logic | Using tools | Agent tasks | Long documents |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | MLX 4-bit | Low | 100% | 100% | 100% | 73% | 100% | 100% | 33% | 78% | 33% | 100% | 100% | 100% |
| Muse Glimmer 1.5 30B | MLX 4-bit | Medium | 83% | 100% | 100% | 73% | 100% | 100% | 100% | 89% | 100% | 100% | 90% | 100% |
| Muse Glimmer 1.5 30B | MLX 4-bit | High | 100% | 100% | 100% | 80% | 100% | 100% | 100% | 67% | 100% | 100% | 90% | 100% |
| Muse Glimmer 1.5 30B | MLX 4-bit | XHigh | 100% | 100% | 100% | 93% | 100% | 100% | 100% | 67% | 100% | 100% | 100% | 100% |
| Qwen3.8 27B | GGUF Q5_K_M | Off | 100% | 87% | 67% | 27% | 75% | 42% | 100% | 22% | 67% | 100% | 90% | 8% |
| Qwen3.8 27B | GGUF Q5_K_M | Low | 100% | 100% | 100% | 93% | 83% | 100% | 67% | 33% | 100% | 93% | 90% | 100% |
| Qwen3.8 27B | GGUF Q5_K_M | Medium | 100% | 100% | 100% | 87% | 100% | 100% | 100% | 33% | 33% | 100% | 78% | 100% |
| Qwen3.8 27B | GGUF Q5_K_M | XHigh | 83% | 100% | 100% | 100% | 92% | 100% | 100% | 67% | 100% | 87% | 90% | 0% |
| Qwen4 35B A3B | MLX oQ6e with MTP | Off | 8% | 80% | 0% | 33% | 50% | 33% | 0% | 11% | 8% | 100% | 46% | 17% |
| Qwen4 35B A3B | MLX oQ6e with MTP | Low | 83% | 100% | 89% | 87% | 67% | 100% | 100% | 78% | 92% | 73% | 90% | 100% |
| Qwen4 35B A3B | MLX oQ6e with MTP | High | 100% | 100% | 100% | 87% | 92% | 100% | 67% | 33% | 100% | 87% | 100% | 83% |
| Qwen4 35B A3B | MLX oQ6e with MTP | XHigh | 100% | 100% | 100% | 80% | 75% | 83% | 33% | 67% | 100% | 93% | 67% | 67% |
| Gemma 4 12B | GGUF QAT Q4_0 | Off | 50% | 93% | 0% | 53% | 58% | 42% | 0% | 78% | 17% | 53% | 56% | 0% |
| Gemma 4 12B | GGUF QAT Q4_0 | On | 8% | 100% | 100% | 100% | 58% | 67% | 33% | 67% | 58% | 100% | 52% | 58% |
| Gemma 4 E4B | MLX 4-bit | Off | 0% | 53% | 0% | 40% | 8% | 8% | 0% | 22% | 17% | 7% | 44% | 0% |
| Gemma 4 E4B | MLX 4-bit | On | 33% | 87% | 0% | 60% | 33% | 50% | 0% | 22% | 42% | 60% | 63% | 0% |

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

The December runs from just before the scores existed, in more detail.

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
| Ternary Bonsai 27B | MLX 2-bit | mlx_lm | on | Sep 14, 2026 | same answer twice 6/6 (6 more gave no answer) |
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
| Ternary Bonsai 27B | MLX 2-bit | oMLX | off | Sep 5, 2026 | 30.6 | 29.9 | 24.3 | 2.4 s | 17.3 s | 81.3 s |
| Qwen3.8 27B | MLX 4-bit | oMLX | off | Sep 5, 2026 | 16.7 | 16.0 | 14.0 | 2.5 s | 57.6 s | 244.1 s |
| Qwen3.8 27B | MLX 8-bit | oMLX | off | Sep 5, 2026 | 8.4 | 8.1 | — | 3.9 s | 22.5 s | — |
| Gemma 4 26B A4B | MLX QAT 6-bit | oMLX | off | Sep 5, 2026 | 57.6 | 50.5 | 39.4 | 1.1 s | 5.2 s | 22.1 s |

On September 5 the MLX 4-bit build of Qwen3.8 waited about three times as long at 8K and 32K as the same files did under mlx_lm two weeks later. I don't know why.

### Short prompts, every build

About 1,000 generated tokens, one request at a time, Apr 23, 2026 to Dec 4, 2026. "Engine" calls the runtime directly (`llama-bench` for GGUF). "Server" goes through the HTTP API with a prompt of about 100 tokens, which is closer to daily use. Figures are medians, with the lowest and highest in brackets after three or more runs. Most of these runs didn't record the thinking setting.

| Model | Build | Runtime | Last tested | Engine tok/s | Server tok/s | First token | Runs |
|---|---|---|---|---:|---:|---:|---:|
| Devstral Small 2 24B | GGUF UD-Q4_K_XL | llama.cpp | Apr 27, 2026 | 17.2 (13.9–18.7) | — | — | 4 |
| Gemma 4 12B | GGUF QAT Q4_0 | llama.cpp | Nov 13, 2026 | 32.9 | 31.6 | 0.38 s | 2 |
| Gemma 4 12B | MLX 8-bit | mlx_vlm | Jun 5, 2026 | — | 20.8 | 0.44 s | 1 |
| Gemma 4 26B A4B | GGUF QAT UD-Q4_K_XL | llama.cpp | Jun 13, 2026 | 84.5 | 74.5 | 0.05 s | 2 |
| Gemma 4 26B A4B | GGUF UD-Q4_K_M | llama.cpp | May 8, 2026 | 58.7 (49.3–60.6) | — | — | 15 |
| Gemma 4 26B A4B | GGUF UD-Q6_K | llama.cpp | May 6, 2026 | 54.6 (53.0–55.8) | — | — | 5 |
| Gemma 4 26B A4B | MLX 4-bit | mlx_lm | May 8, 2026 | 78.2 | 62.7 (60.1–63.1) | 0.50 s | 5 |
| Gemma 4 26B A4B | MLX 4-bit | mlx_vlm | Jun 5, 2026 | — | 76.3 | 0.39 s | 1 |
| Gemma 4 26B A4B | MLX QAT 6-bit | mlx_lm | Nov 13, 2026 | 61.0 | 53.1 | 1.70 s | 4 |
| Gemma 4 31B | GGUF Q4_K_M | llama.cpp | May 9, 2026 | 13.8 (13.0–14.0) | — | — | 5 |
| Gemma 4 31B | GGUF Q6_K | llama.cpp | May 6, 2026 | 10.5 | — | — | 1 |
| Gemma 4 31B | MLX 4-bit | mlx_lm | Jun 13, 2026 | 9.3 | 8.6 | 1.44 s | 2 |
| Gemma 4 31B | MLX 4-bit | mlx_vlm | Jun 5, 2026 | — | 9.6 | 0.93 s | 1 |
| Gemma 4 31B base | MLX 4-bit | mlx_lm | May 8, 2026 | — | 13.9 | 0.91 s | 2 |
| Gemma 4 E4B | MLX 4-bit | mlx_vlm | Nov 13, 2026 | — | 52.2 | 0.19 s | 2 |
| Granite 4.0 H Tiny | GGUF Q4_K_M | llama.cpp | May 8, 2026 | 108.2 (100.3–109.1) | — | — | 9 |
| Granite 4.0 H Tiny | GGUF Q6_K | llama.cpp | May 6, 2026 | 98.5 | — | — | 1 |
| Granite 4.0 H Tiny | MLX 4-bit | mlx_lm | May 8, 2026 | 163.8 | 101.8 | 0.17 s | 4 |
| Granite 4.1 8B | GGUF Q6_K (imatrix) | llama.cpp | Apr 27, 2026 | 34.3 (30.3–36.2) | — | — | 4 |
| Hemmingway-1 27B | MLX 6-bit | mlx_lm | Nov 13, 2026 | 12.1 | — | — | 1 |
| Muse Glimmer 30B | GGUF Q4_K_M | llama.cpp | Nov 13, 2026 | 15.7 | 16.4 | 0.91 s | 3 |
| Muse Glimmer 30B | MLX 4-bit | mlx_vlm | Aug 13, 2026 | — | 17.0 | 0.99 s | 1 |
| Qwen3 Coder 30B A3B | GGUF UD-Q4_K_XL | llama.cpp | May 1, 2026 | 80.2 (70.5–82.3) | — | — | 6 |
| Qwen3 Coder Next | GGUF Q4_K_M | llama.cpp | Apr 23, 2026 | 55.8 | — | — | 2 |
| Qwen3 Coder Next | GGUF UD-IQ3_S | llama.cpp | Apr 23, 2026 | 53.7 | — | — | 1 |
| Qwen3 Coder Next | GGUF UD-IQ4_XS | llama.cpp | Apr 27, 2026 | 50.8 (43.8–50.8) | — | — | 5 |
| Qwen3 Coder Next | GGUF UD-Q4_K_XL | llama.cpp | Apr 23, 2026 | 46.9 | — | — | 1 |
| Qwen3.5 27B | MLX 4-bit | mlx_lm | Jun 13, 2026 | 17.9 (16.9–18.2) | 15.6 (15.5–16.4) | 0.80 s | 6 |
| Qwen3.5 27B | MLX 4-bit | mlx_vlm | Jun 5, 2026 | — | 17.9 | 0.63 s | 1 |
| Qwen3.5 27B Claude Distill | GGUF Q4_K_M (imatrix) | llama.cpp | Apr 23, 2026 | 15.1 | — | — | 1 |
| Qwen3.5 35B A3B | MLX 4-bit | mlx_lm | May 8, 2026 | 102.0 | 65.6 (62.1–67.8) | 0.53 s | 8 |
| Qwen3.5 35B A3B | MLX 4-bit | mlx_vlm | Jun 5, 2026 | — | 99.3 | 0.54 s | 1 |
| Qwen3.5 35B A3B | MLX 6-bit | mlx_lm | Jun 13, 2026 | 62.3 | 37.1 | 0.77 s | 2 |
| Qwen3.5 9B | GGUF Q4_K_M | llama.cpp | May 4, 2026 | 43.7 (42.5–44.7) | — | — | 3 |
| Qwen3.6 27B | GGUF Q4_K_M | llama.cpp | May 8, 2026 | 14.5 (13.9–15.1) | — | — | 12 |
| Qwen3.6 27B | GGUF Q6_K | llama.cpp | May 7, 2026 | 11.4 (10.4–11.9) | — | — | 6 |
| Qwen3.6 27B | GGUF Q8_0 | llama.cpp | Apr 23, 2026 | 9.6 | — | — | 1 |
| Qwen3.6 27B | GGUF UD-Q4_K_XL | llama.cpp | Apr 27, 2026 | 12.5 (1.0–13.5) | — | — | 4 |
| Qwen3.6 35B A3B | GGUF MXFP4 | llama.cpp | May 4, 2026 | 55.2 | — | — | 1 |
| Qwen3.6 35B A3B | GGUF Q8_0 | llama.cpp | Apr 23, 2026 | 55.0 | — | — | 1 |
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
| Ternary Bonsai 27B | MLX 2-bit | mlx_lm | Sep 14, 2026 | — | 28.6 | 2.40 s | 2 |

## Builds tested

| Model | Build | Weights | Source | First tested | Last tested |
|---|---|---|---|---|---|
| Devstral Small 2 24B | GGUF UD-Q4_K_XL | 14.5 GB | [unsloth](https://huggingface.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF) | Apr 27, 2026 | Apr 27, 2026 |
| Gemma 4 12B | GGUF QAT Q4_0 | 7.0 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/gemma-4-12B-it-QAT-GGUF) | Nov 13, 2026 | Dec 24, 2026 |
| Gemma 4 12B | MLX 8-bit | 12.7 GB | [mlx-community](https://huggingface.co/mlx-community/gemma-4-12B-it-8bit) | Jun 5, 2026 | Jun 5, 2026 |
| Gemma 4 26B A4B | GGUF QAT UD-Q4_K_XL | 14.2 GB | [unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) | Jun 13, 2026 | Jul 28, 2026 |
| Gemma 4 26B A4B | GGUF UD-Q4_K_M | 16.9 GB | [unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | Apr 27, 2026 | May 8, 2026 |
| Gemma 4 26B A4B | GGUF UD-Q6_K | 23.2 GB | [unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | Apr 27, 2026 | May 6, 2026 |
| Gemma 4 26B A4B | MLX 4-bit | 15.3 GB | [mlx-community](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) | May 6, 2026 | Jun 5, 2026 |
| Gemma 4 26B A4B | MLX QAT 6-bit | 21.8 GB | [mlx-community](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-6bit) | Jun 13, 2026 | Nov 13, 2026 |
| Gemma 4 31B | GGUF Q4_K_M | 18.3 GB | [unsloth](https://huggingface.co/unsloth/gemma-4-31b-it-GGUF) | Apr 23, 2026 | May 9, 2026 |
| Gemma 4 31B | GGUF Q6_K | 25.2 GB | [unsloth](https://huggingface.co/unsloth/gemma-4-31b-it-GGUF) | May 6, 2026 | May 6, 2026 |
| Gemma 4 31B | MLX 4-bit | 18.4 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/gemma-4-31B-it-MLX-4bit) | Jun 5, 2026 | Jun 13, 2026 |
| Gemma 4 31B base | MLX 4-bit | 18.4 GB | [mlx-community](https://huggingface.co/mlx-community/gemma-4-31b-4bit) | May 6, 2026 | May 8, 2026 |
| Gemma 4 E4B | MLX 4-bit | 6.8 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/gemma-4-E4B-it-MLX-4bit) | Jun 5, 2026 | Dec 24, 2026 |
| Granite 4.0 H Tiny | GGUF Q4_K_M | 4.2 GB | [ibm-granite](https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF) | Apr 27, 2026 | May 8, 2026 |
| Granite 4.0 H Tiny | GGUF Q6_K | 5.7 GB | [ibm-granite](https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF) | May 6, 2026 | May 6, 2026 |
| Granite 4.0 H Tiny | MLX 4-bit | 3.9 GB | [mlx-community](https://huggingface.co/mlx-community/granite-4.0-h-tiny-4bit) | May 6, 2026 | May 8, 2026 |
| Granite 4.1 8B | GGUF Q6_K (imatrix) | 7.2 GB | [mradermacher](https://huggingface.co/mradermacher/granite-4.1-8b-i1-GGUF) | Apr 27, 2026 | Apr 27, 2026 |
| Hemmingway-1 27B | MLX 6-bit | 21.9 GB | [hermitdave](https://huggingface.co/hermitdave/Hemmingway-1-MLX-6bit) | Nov 13, 2026 | Nov 13, 2026 |
| Muse Glimmer 1.5 30B | MLX 4-bit | 19.5 GB | [mlx-community](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit) | Dec 19, 2026 | Dec 25, 2026 |
| Muse Glimmer 30B | GGUF Q4_K_M | 16.8 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Muse-Glimmer-30B-GGUF) | Sep 13, 2026 | Nov 13, 2026 |
| Muse Glimmer 30B | MLX 4-bit | 19.4 GB | [mlx-community](https://huggingface.co/mlx-community/Muse-Glimmer-30B-4bit) | Aug 13, 2026 | Aug 13, 2026 |
| NemoChonk Nano 95B A7B Preview | MLX oQ3e with MTP | 50.0 GB | [mlx-community](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp) | Dec 18, 2026 | Dec 19, 2026 |
| Qwen3 Coder 30B A3B | GGUF UD-Q4_K_XL | 17.7 GB | [unsloth](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF) | Apr 27, 2026 | May 1, 2026 |
| Qwen3 Coder Next | GGUF Q4_K_M | 48.5 GB | [unsloth](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF) | Apr 23, 2026 | Apr 23, 2026 |
| Qwen3 Coder Next | GGUF UD-IQ3_S | 29.7 GB | [unsloth](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF) | Apr 23, 2026 | Apr 23, 2026 |
| Qwen3 Coder Next | GGUF UD-IQ4_XS | 38.4 GB | [unsloth](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF) | Apr 23, 2026 | Apr 27, 2026 |
| Qwen3 Coder Next | GGUF UD-Q4_K_XL | 49.6 GB | [unsloth](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF) | Apr 23, 2026 | Apr 23, 2026 |
| Qwen3.5 27B | MLX 4-bit | 16.1 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen3.5-27B-4bit) | May 6, 2026 | Jun 13, 2026 |
| Qwen3.5 27B Claude Distill | GGUF Q4_K_M (imatrix) | 16.5 GB | [mradermacher](https://huggingface.co/mradermacher/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-i1-GGUF) | Apr 23, 2026 | Apr 23, 2026 |
| Qwen3.5 35B A3B | MLX 4-bit | 20.4 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen3.5-35B-A3B-4bit) | May 6, 2026 | Jun 5, 2026 |
| Qwen3.5 35B A3B | MLX 6-bit | 29.1 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen3.5-35B-A3B-6bit) | Jun 13, 2026 | Jun 13, 2026 |
| Qwen3.5 9B | GGUF Q4_K_M | 5.6 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.5-9B-GGUF), [unsloth](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) | Apr 30, 2026 | May 4, 2026 |
| Qwen3.6 27B | GGUF Q4_K_M | 16.5 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.6-27B-GGUF) | Apr 30, 2026 | May 8, 2026 |
| Qwen3.6 27B | GGUF Q6_K | 22.1 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.6-27B-GGUF) | Apr 27, 2026 | May 7, 2026 |
| Qwen3.6 27B | GGUF Q8_0 | 28.6 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.6-27B-GGUF), [unsloth](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF) | Apr 23, 2026 | Apr 23, 2026 |
| Qwen3.6 27B | GGUF UD-Q4_K_XL | 17.6 GB | [unsloth](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF) | Apr 27, 2026 | Apr 27, 2026 |
| Qwen3.6 35B A3B | GGUF MXFP4 | 21.7 GB | [unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | May 4, 2026 | May 4, 2026 |
| Qwen3.6 35B A3B | GGUF Q8_0 | 36.9 GB | [unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | Apr 23, 2026 | Apr 23, 2026 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_M | 22.1 GB | [unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | Apr 23, 2026 | Dec 4, 2026 |
| Qwen3.6 35B A3B | GGUF UD-Q4_K_XL with MTP | 22.9 GB | [unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) | Jun 13, 2026 | Jun 13, 2026 |
| Qwen3.6 35B A3B | GGUF UD-Q6_K | 29.3 GB | [unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | Apr 27, 2026 | May 7, 2026 |
| Qwen3.6 35B A3B | MLX 4-bit | 20.4 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) | Aug 13, 2026 | Aug 13, 2026 |
| Qwen3.8 27B | GGUF Q4_K_M | 17.4 GB | [bartowski](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF), [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF) | Sep 13, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | GGUF Q5_K_M | 20.9 GB | [bartowski](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) | Sep 19, 2026 | Dec 25, 2026 |
| Qwen3.8 27B | GGUF Q6_K | 23.9 GB | [bartowski](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) | Sep 19, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | MLX 4-bit | 16.1 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-4bit) | Sep 5, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | MLX 5-bit | 19.4 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-5bit) | Sep 19, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | MLX 6-bit | 22.8 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-6bit) | Sep 19, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | MLX 8-bit | 29.5 GB | [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-8bit) | Sep 5, 2026 | Sep 19, 2026 |
| Qwen3.8 27B | MLX oQ4 | 16.7 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen3.8-27B-oQ4) | Sep 19, 2026 | Nov 13, 2026 |
| Qwen4 35B A3B | GGUF Q4_K_M | 36.0 GB | [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | Dec 4, 2026 | Dec 11, 2026 |
| Qwen4 35B A3B | MLX oQ6e with MTP | 48.7 GB | [mlx-community](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp) | Dec 5, 2026 | Dec 24, 2026 |
| Ternary Bonsai 27B | MLX 2-bit | 8.5 GB | [prism-ml](https://huggingface.co/prism-ml/Ternary-Bonsai-27B-mlx-2bit) | Sep 5, 2026 | Sep 14, 2026 |

## What isn't here

- **llama.cpp server speeds from May 2026.** Every model read about 58 tok/s, whatever its size, so the server was probably still running a single model. The direct engine speeds from that month are fine.
- **MLX speeds from April 2026.** The token counts behind them weren't recorded, and some are impossible.
- **Speeds estimated from word counts.** They can be far off.
- **Written answers scored by a cloud model in spring 2026.** That breaks the rule that code does the grading.
- **Experiments with cache settings, speculative decoding and parallel requests.** They compare settings rather than models.
