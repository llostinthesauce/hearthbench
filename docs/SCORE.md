# The Hearthbench score

One number out of 100 for how well a model does the work in this repo, on your own machine. The scores I've measured are at the top of [the results page](RESULTS.md).

**100 means full marks on a fixed set of 174 tasks.** It isn't scaled to a cloud model, so a score won't move because someone released something new. Speed is measured in the same run and shown beside the score, never inside it.

There are two versions. Most of this page is about version 1, the full test. [Version 2](#version-2) is shorter and harder, and tests every thinking level.

## Run it

```bash
llm bench challenge --fetch --dry-run    # once: download the small public question set
llm bench --prepare-tokenizer            # once: only needed for the speed figure
llm bench score --model gemma4e4b --quick    # a few minutes: check your setup, no score
llm bench score --model gemma4e4b            # the full run
llm results                                  # add it to the results page
```

Two of the everyday tasks run through the Pi coding agent, once per round, so `pi` has to be installed. The model needs a 65,536-token context and room for 32,768 tokens per reply.

A full run can take hours on a slow model. If it stops, or a request fails, finish it with the command it prints:

```bash
llm bench score --resume results/score_20261223_120000_abc123
```

That asks only what's missing. It never asks a question again to get a better answer, and it refuses if the model, runtime version or tasks have changed.

## What counts

| Part | Tasks | Points |
|---|---:|---:|
| **Everyday work** | | **25** |
| Everyday work: code review, data, evidence, changing requirements, tool workflows and Pi projects | 30 | 25 |
| **Hard problems** | | **25** |
| Hard problems: agent tasks, state machines, counting and logic | 15 | 25 |
| **Tools and agents** | | **20** |
| Agent tasks | 8 | 7 |
| Tool workflows | 5 | 5 |
| Tool calls | 23 | 3 |
| Same questions, no tools | 5 | 3 |
| Call format | 3 | 2 |
| **Challenge questions** | | **15** |
| Challenge questions: three rounds from six public or simulated sets | 18 | 15 |
| **Basics** | | **15** |
| Reasoning | 14 | 3 |
| Grounding | 12 | 3 |
| Long context | 6 | 3 |
| Instructions | 12 | 2 |
| Find a fact | 15 | 2 |
| Same answer twice | 8 | 2 |

The weights are a judgment call. Everyday work and hard problems make up half the score. Good models pass nearly all of the basics, so those count for less. The four larger models I ran in December also got about 95% or more on 15 of the 30 everyday tasks, so expect the hard problems and challenge questions to do most of the separating. [What each suite checks](BENCHMARKS.md#quality-evals).

## Rules

- **Code grades everything.** No model judges another.
- **Same tasks and limits for every model.** Each reply gets 32,768 tokens, thinking included.
- **Thinking runs at the model's highest setting,** in Pi too. Sampling uses the model's own defaults, except "same answer twice", which needs temperature 0.
- **Everyday work earns partial credit** for each check passed, and its six groups count equally. Everywhere else an answer is right or wrong.
- **A reply cut off by the limit is wrong.** So is a request the server refuses twice, because the score covers a build on its runtime.
- **A failed or timed-out request isn't a wrong answer.** It leaves the run unfinished, and an unfinished run has no score.
- **Format is mostly reported, not scored.** Right values in a Markdown wrapper keep their credit. An answer buried in an explanation when the task asked for the answer alone doesn't, and neither does a missed format where format is the test, as in "Instructions".

## Reading a score

The ± is a rough 95% range based on how few tasks there are. If two ranges overlap, call it a tie. The real doubt is a little larger, because some tasks repeat across rounds and because the everyday grader can miss a correct answer that's worded unusually.

That grader looks for specific statements, so I checked it by reading 104 saved answers from six builds and correcting it in both directions. It knows those answers' phrasing best, and a new model's can still trip it up. Two known gaps:

- Listing each batch's rows as "rows: 23" can look like a competing total.
- An answer that spreads one point across many short list items can lose credit for it.

A score belongs to one build on one runtime. Another quantization of the same model is another row.

Some of these questions are public, and all the answers are in this repo. A future model could have trained on them.

## Versions

A version is frozen. Its tasks, prompts, seeds, weights, limits and grading are fixed, and a hash of the tasks is stored in [`scripts/hearth_score.py`](../scripts/hearth_score.py). `llm bench score` won't start if the tasks don't match it, and the results page only shows runs that do. A test fails when the grading code changes, so the change either gets checked or becomes a new version.

Anything that could move a score means a new version, and versions are never ranked together. Runs from before the score existed don't get one, because they used different tasks and limits.

## Version 2

Version 1 takes hours on a slow model and only tests the highest thinking level. Version 2 asks fewer, harder questions, and asks them again at every level a model has.

- **Twelve kinds of question,** in four groups: everyday work, code, reasoning, and tools and documents. Every kind is worth the same.
- **Three rounds.** Each round asks one of every kind with new numbers, so that's 36 questions at each thinking level. Every model gets the same ones.
- **Partly right answers earn part of the points.** Breaking a rule in an agent task earns none.
- **Each reply gets 16,384 tokens,** thinking included. A reply that hits the limit earns nothing.
- **Thinking levels come from the model's card,** and a run checks that the server passes them on before it asks anything.

```bash
llm bench score --model gemma4e4b --v2                 # every level, three rounds
llm bench score --model gemma4e4b --v2 --rounds 1      # a first look
llm bench score --model gemma4e4b --v2 --minutes 60    # stop after an hour and resume later
.venv/bin/python scripts/score_page.py                 # redraw the picture and the interactive page
```

Version 2 is frozen too. A test fails when its questions or grading change, and the results page only shows runs that match. One rule was fixed after the first runs: an agent task asks for a single try at an outdated edit, and a try that came late used to cost the whole task. Those answers were graded again under the fixed rule.

It's a different and harder test than version 1, so the two scores can't be compared.
