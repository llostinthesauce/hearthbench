#!/usr/bin/env python3
"""
bench_quality.py — run the quality evals against a served model.

Speed benchmarks and quality evals answer different questions, and only the pair
is decision-grade: 60 tok/s is not a win if the quant lost 12 points of GSM8K.
This runner writes a CSV with the same run/model/backend columns the speed
benchmarks use, so `aggregate_results.py` can join them into one leaderboard.

Examples
--------
    # Offline suite against a running llama-server, nothing downloaded:
    python3 scripts/bench_quality.py --model qwen35 --url http://127.0.0.1:8080/v1

    # Add the public datasets (one-time download into evals/.cache/):
    python3 scripts/bench_quality.py --model qwen35 --evals tier1 tier2 --fetch

    # Include HumanEval, which executes model-written code (read the warning):
    python3 scripts/bench_quality.py --model qwen35 --evals humaneval \\
        --fetch --allow-code-execution

    # See what would run without touching a server:
    python3 scripts/bench_quality.py --model qwen35 --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.core import Case, EvalClient, Score  # noqa: E402
from evals.datasets.fetch import FetchDisabled  # noqa: E402
from evals.registry import EVALS, SUMMARIZERS, resolve  # noqa: E402
from scripts.model_policy import required_reasoning_effort  # noqa: E402

FIELDS = [
    "timestamp", "run_id", "model_name", "backend", "eval_name", "case_id",
    "score", "passed", "metric", "detail", "prompt_tokens", "completion_tokens",
    "latency_s", "status", "quant", "context_len", "depth", "group", "repeat",
    "category", "response_chars", "stop_reason", "task_id",
]

DEFAULT_EVALS = ["tier1"]

# Consecutive request failures before an eval gives up on the server.
MAX_CONSECUTIVE_FAILURES = 3


def _model_slug(model: str) -> str:
    """Filename-safe short name.

    mlx_vlm.server requires the model id to be an absolute filesystem path, so
    `--model` is routinely a full path under the user's home. Using it verbatim
    would stamp that path into every result filename, so take the basename.
    """
    name = model.rstrip("/").split("/")[-1] or "model"
    return "".join(ch if (ch.isalnum() or ch in "-._") else "_" for ch in name)[:80]


def _csv_append(rows: List[Dict[str, Any]], path: Path) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def _case_row(case: Case, score: Score, response, eval_name: str, metric: str,
              base: Dict[str, Any]) -> Dict[str, Any]:
    return {
        **base,
        "eval_name": eval_name,
        "case_id": case.case_id,
        "score": round(score.value, 4),
        "passed": int(score.passed),
        "metric": metric,
        "detail": score.detail[:300],
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
        "latency_s": round(response.latency_s, 3),
        # Truncation must not read as "ok" here: aggregate_results._quality_summary
        # scores every ok row, so a reasoning model that never got to answer would
        # be counted as answering wrongly.
        "status": (
            "truncated_before_answer" if response.truncated_before_answer
            else "truncated_partial_answer" if response.truncated
            else "ok" if response.ok
            else response.error[:120]
        ),
        "context_len": case.meta.get("context_len", ""),
        "depth": case.meta.get("depth", ""),
        "group": case.meta.get("group", ""),
        "repeat": case.meta.get("repeat", ""),
        "category": case.meta.get("category", ""),
        "response_chars": len(response.text),
        "stop_reason": case.meta.get("stop_reason", response.finish_reason),
        "task_id": case.meta.get("task_id", ""),
    }


def _run_self_driven(spec, cases: List[Case], client: EvalClient, base: Dict[str, Any],
                     verbose: bool, run_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Row-building for evals that executed their own trajectories."""
    started = time.perf_counter()
    trace_dir = None
    if spec.suite == "advanced_tools" and run_kwargs.get("transcript_dir") is not None:
        trace_dir = Path(run_kwargs["transcript_dir"]) / base["run_id"] / spec.name
        run_kwargs = {**run_kwargs, "transcript_dir": trace_dir}
    try:
        pairs = spec.run_cases(cases, client, **run_kwargs)
    except Exception as exc:  # noqa: BLE001 — one suite must not kill the matrix
        print(f"    ABORT {spec.name}: {type(exc).__name__}: {exc}")
        return {"eval": spec.name, "status": f"harness_error:{type(exc).__name__}", "cases": len(cases)}

    scores = [pair[0] for pair in pairs]
    responses = [pair[1] for pair in pairs]
    rows = []
    for case, score, response in zip(cases, scores, responses):
        row = _case_row(case, score, response, spec.name, spec.metric, base)
        # Agent rows carry their own extra state; the CSV writer ignores unknown
        # keys, and the JSON summary keeps them.
        row["stop_reason"] = case.meta.get("stop_reason", response.finish_reason)
        rows.append(row)
        if verbose or not score.passed:
            print(f"    {case.case_id} · {'PASS' if score.passed else 'FAIL'} · {score.detail}", flush=True)

    ok = [s for s, r in zip(scores, responses) if r.ok and not r.truncated]
    truncated = sum(r.truncated for r in responses)
    errors = sum(1 for r in responses if not r.ok)
    mean = sum(s.value for s in ok) / len(ok) if ok else 0.0
    strict = sum(1 for s in ok if s.passed) / len(ok) if ok else 0.0
    summary: Dict[str, Any] = {
        "eval": spec.name,
        "status": "ok" if ok else "all_truncated" if truncated else "all_requests_failed",
        "tier": spec.tier,
        "metric": spec.metric,
        "cases": len(cases),
        "scored": len(ok),
        "errors": errors,
        "truncated_before_answer": sum(r.truncated_before_answer for r in responses),
        "truncated_partial_answer": sum(r.truncated and not r.truncated_before_answer for r in responses),
        "mean_score": round(mean, 4),
        "strict_pass_rate": round(strict, 4),
        "wall_s": round(time.perf_counter() - started, 1),
    }
    summarizer = SUMMARIZERS.get(spec.name)
    if summarizer is not None:
        summary["breakdown"] = summarizer(rows)
    if trace_dir is not None:
        summary["transcripts"] = str(trace_dir)
    print(f"  → {spec.name}: {spec.metric} {mean:.3f} · strict {strict:.3f} "
          f"· {len(ok)}/{len(cases)} scored · {errors} error(s) · {summary['wall_s']}s")
    return {"summary": summary, "rows": rows}


def _scale_budget(cases: List[Case], scale: float) -> List[Case]:
    """Multiply every case's max_tokens.

    Reasoning models spend their budget in `reasoning_content` before writing a
    single character of answer. Gemma 4 26B consumes 768 tokens thinking about a
    three-bullet-list prompt and returns empty content — measured, not
    hypothetical. Each eval's default is sized for a non-thinking model, so
    thinking models need headroom rather than a different grader.
    """
    if scale == 1.0:
        return cases
    # `replace` rather than a fresh Case: a hand-listed constructor silently
    # drops any field added later, and a tool-use case rebuilt without its
    # `tools` would quietly become an ordinary prompt that can never pass.
    return [replace(c, max_tokens=max(16, int(c.max_tokens * scale))) for c in cases]


def run_eval(spec, client: EvalClient, base: Dict[str, Any], build_kwargs: Dict[str, Any],
             dry_run: bool, verbose: bool, token_scale: float = 1.0,
             run_kwargs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute one eval end to end and return its summary block."""
    try:
        cases = _scale_budget(spec.build_cases(**build_kwargs), token_scale)
    except FetchDisabled as exc:
        print(f"  SKIP {spec.name}: {exc}")
        return {"eval": spec.name, "status": "skipped_no_data", "cases": 0}
    except Exception as exc:  # noqa: BLE001 - one bad eval must not kill the run
        print(f"  SKIP {spec.name}: build failed ({exc})")
        return {"eval": spec.name, "status": f"skipped_build_error:{exc}", "cases": 0}

    if not cases:
        print(f"  SKIP {spec.name}: produced no cases")
        return {"eval": spec.name, "status": "skipped_empty", "cases": 0}

    if dry_run:
        print(f"  [DRY RUN] {spec.name}: {len(cases)} case(s), metric={spec.metric}")
        return {"eval": spec.name, "status": "dry_run", "cases": len(cases)}

    print(f"\n  {spec.name} — {len(cases)} case(s) · {spec.description}")

    # Evals that drive their own multi-turn loop (the agent suite) cannot use the
    # request loop below: one "case" is a whole trajectory with tool execution in
    # between turns. They return (Score, Response) themselves and skip straight to
    # row building, so their timings and error handling stay in the same columns.
    if spec.run_cases is not None:
        return _run_self_driven(spec, cases, client, base, verbose, run_kwargs or {})

    responses, texts = [], []
    started = time.perf_counter()
    consecutive_failures = 0
    aborted = ""
    for index, case in enumerate(cases, start=1):
        case_started = time.perf_counter()
        response = client.complete(case)
        responses.append(response)
        texts.append(response.text)

        # Circuit breaker. A server that stops answering does not start again on
        # its own, and every subsequent case costs a full per-request timeout —
        # 25 long-context cases against a wedged llama-server is four hours of
        # grinding that looks exactly like slow inference. Measured: llama-server
        # at -c 262144 wedges on a 131K-token prompt and never recovers.
        consecutive_failures = 0 if response.ok else consecutive_failures + 1
        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            aborted = (
                f"aborted after {consecutive_failures} consecutive failures "
                f"({response.error[:80]}) — server is not answering"
            )
            print(f"    ABORT {spec.name}: {aborted}", flush=True)
            break
        # Every case is reported, not a sample. A long-context eval can spend
        # minutes on a single prompt, and silence during it is indistinguishable
        # from a wedged server — which is exactly what it looked like the first
        # time this suite met a llama-server that was still loading.
        if response.truncated_before_answer:
            state = f"TRUNCATED (all {response.completion_tokens} tokens went to reasoning)"
        elif response.truncated:
            state = "TRUNCATED (partial answer)"
        elif response.ok:
            state = "ok"
        else:
            state = response.error[:70]
        if verbose or state != "ok" or index == 1 or index % 5 == 0 or index == len(cases):
            print(f"    [{index}/{len(cases)}] {case.case_id} · {state} "
                  f"({time.perf_counter() - case_started:.1f}s)", flush=True)

    # The breaker may have stopped short; score only what actually ran.
    cases = cases[:len(responses)]

    # A response that never reached an answer is a harness problem, not a wrong
    # answer. Scoring it would blame the model for a token budget we chose.
    usable = [not r.truncated for r in responses]

    # Evals whose cases are only meaningful together (determinism) score in bulk.
    if spec.score_all is not None:
        scores = spec.score_all(cases, texts)
    else:
        scorer = spec.score_response
        scores = [
            (scorer(case, response) if scorer is not None else spec.score(case, text))
            if (response.ok and ok_to_score)
            else Score(value=0.0, passed=False,
                       detail="generation truncated" if response.ok else response.error[:200])
            for case, text, response, ok_to_score in zip(cases, texts, responses, usable)
        ]

    rows = [
        _case_row(case, score, response, spec.name, spec.metric, base)
        for case, score, response in zip(cases, scores, responses)
    ]

    scored = [s for s, r, u in zip(scores, responses, usable) if r.ok and u]
    mean = sum(s.value for s in scored) / len(scored) if scored else 0.0
    strict = sum(1 for s in scored if s.passed) / len(scored) if scored else 0.0
    errors = sum(1 for r in responses if not r.ok)
    truncated = sum(r.truncated for r in responses)

    summary: Dict[str, Any] = {
        "eval": spec.name,
        "status": "ok" if scored else ("all_truncated" if truncated else "all_requests_failed"),
        "tier": spec.tier,
        "metric": spec.metric,
        "cases": len(cases),
        "scored": len(scored),
        "errors": errors,
        "truncated_before_answer": sum(r.truncated_before_answer for r in responses),
        "truncated_partial_answer": sum(r.truncated and not r.truncated_before_answer for r in responses),
        "mean_score": round(mean, 4),
        "strict_pass_rate": round(strict, 4),
        "wall_s": round(time.perf_counter() - started, 1),
    }
    if aborted:
        summary["status"] = "aborted"
        summary["aborted"] = aborted
    if truncated:
        summary["warning"] = (
            f"{truncated}/{len(cases)} responses reached the generation limit. "
            "Excluded from the score. Check the partial and missing answer counts."
        )

    summarizer = SUMMARIZERS.get(spec.name)
    if summarizer is not None:
        summary["breakdown"] = summarizer(rows)

    note = f" · {truncated} truncated" if truncated else ""
    # "0.000" would read as a failing score when in fact nothing was scorable.
    figures = (
        f"{spec.metric} {mean:.3f} · strict {strict:.3f}" if scored
        else f"{spec.metric} n/a (nothing scorable)"
    )
    print(
        f"  → {spec.name}: {figures} "
        f"· {len(scored)}/{len(cases)} scored · {errors} error(s){note} "
        f"· {summary['wall_s']}s"
    )
    if truncated:
        print(f"     WARNING: {summary['warning']}")
    return {"summary": summary, "rows": rows}


def _token_scale(model: str, requested: Optional[float]) -> float:
    if requested is not None:
        return requested
    return 4.0 if required_reasoning_effort(model) else 1.0


def run_suite(
    model: str,
    eval_names: List[str],
    output_dir: Path,
    api_base: str = "http://127.0.0.1:8080/v1",
    api_key: str = "",
    backend: str = "unknown",
    quant: str = "?",
    ctx_cap: int = 131072,
    limit: int = 0,
    repeats: int = 3,
    seed: int = 20260728,
    allow_fetch: bool = False,
    allow_code_execution: bool = False,
    timeout: int = 600,
    verbose: bool = False,
    token_scale: Optional[float] = None,
    enable_thinking: bool = False,
    run_kwargs: Optional[Dict[str, Any]] = None,
    agent_tasks: Tuple[str, ...] = (),
    reasoning_effort: Optional[str] = None,
) -> Path:
    """Run the named evals and write CSV + JSON. Returns the CSV path.

    Exposed as a function so the TUI can drive the suite the same way it drives
    the speed benchmarks, rather than shelling out and reparsing stdout.
    """
    specs = resolve(eval_names)
    if allow_code_execution:
        os.environ["HUMANEVAL_ALLOW_EXEC"] = "1"
    token_scale = _token_scale(model, token_scale)

    client = EvalClient(
        api_base=api_base,
        model=model,
        api_key=api_key,
        timeout=timeout,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )
    problem = client.probe(wait_s=300)
    if problem:
        print(f"  SKIP all evals: {problem}")
        return output_dir / "quality_unavailable.csv"
    run_id = str(uuid.uuid4())[:8]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if any(spec.suite == "advanced_tools" for spec in specs):
        stamp = f"{stamp}_{run_id}"
    base = {
        "timestamp": datetime.now().isoformat(),
        "run_id": run_id,
        "model_name": model,
        "backend": backend.upper(),
        "quant": quant,
    }
    build_kwargs: Dict[str, Any] = {
        "seed": seed,
        "allow_fetch": allow_fetch,
        "ctx_cap": ctx_cap,
        "repeats": repeats,
        "agent_tasks": agent_tasks,
    }
    if limit:
        build_kwargs["limit"] = limit

    all_rows: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    for spec in specs:
        result = run_eval(spec, client, base, dict(build_kwargs), False, verbose, token_scale,
                          run_kwargs=run_kwargs)
        if "rows" in result:
            all_rows.extend(result["rows"])
            summaries.append(result["summary"])
        else:
            summaries.append(result)

    output_dir.mkdir(parents=True, exist_ok=True)
    slug = _model_slug(model)
    csv_path = output_dir / f"quality_{slug}_{stamp}.csv"
    json_path = output_dir / f"quality_{slug}_{stamp}.json"
    if all_rows:
        _csv_append(all_rows, csv_path)
    json_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "model": model,
                "backend": backend,
                "quant": quant,
                "endpoint": api_base,
                "thinking": "enabled" if client.enable_thinking else "disabled",
                **({"reasoning_effort": client.reasoning_effort} if client.reasoning_effort is not None else {}),
                "token_scale": token_scale,
                "generated_at": datetime.now().isoformat(),
                "evals": summaries,
            },
            indent=2,
        )
        + "\n"
    )
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run quality evals against an OpenAI-compatible local server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--model", required=True, help="Model id the server expects")
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", default="", help="Bearer token, if the server needs one")
    parser.add_argument("--evals", nargs="+", default=DEFAULT_EVALS,
                        help=f"Eval names, or tier1/tier1_all/tier2/advanced_tools/all. "
                             f"Known: {', '.join(sorted(EVALS))}")
    parser.add_argument("--agent-tasks", nargs="+", default=[],
                        help="Agentic task IDs or local_short (three local investigation tasks)")
    parser.add_argument("--backend", default="unknown", help="Backend label for the CSV")
    parser.add_argument("--quant", default="?", help="Quant label for the CSV")
    parser.add_argument("--ctx-cap", type=int, default=131072, help="Context cap for NIAH sizing")
    parser.add_argument("--limit", type=int, default=0,
                        help="Cap cases per eval (0 = each eval's own default)")
    parser.add_argument("--repeats", type=int, default=3, help="Repeats for the determinism eval")
    parser.add_argument("--seed", type=int, default=20260728, help="Sampling seed")
    parser.add_argument("--fetch", action="store_true",
                        help="Permit downloading tier-2 datasets into evals/.cache/")
    parser.add_argument("--allow-code-execution", action="store_true",
                        help="Permit HumanEval to execute model-written code (see its docstring)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "quality")
    parser.add_argument("--timeout", type=int, default=600, help="Per-request timeout (s)")
    parser.add_argument("--wait-ready", type=int, default=300,
                        help="Seconds to wait for the server to finish loading before giving up")
    parser.add_argument("--token-scale", type=float,
                        help="Multiply each eval's max_tokens (default 4 for Qwen4, 1 elsewhere).")
    parser.add_argument("--enable-thinking", action="store_true",
                        help="Enable reasoning for other models. Qwen4 always uses xhigh.")
    parser.add_argument("--reasoning-effort",
                        help="Set an explicit effort such as xhigh or off. Qwen4 always uses xhigh.")
    parser.add_argument("--transcript-dir", type=Path,
                        help="Where agent trajectories and advanced tool traces are written "
                             "(default: <output-dir>/transcripts)")
    parser.add_argument("--verbose", action="store_true", help="Print every case")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan, contact nothing")
    args = parser.parse_args()

    specs = resolve(args.evals)

    if args.allow_code_execution:
        os.environ["HUMANEVAL_ALLOW_EXEC"] = "1"
    elif any(spec.needs_code_execution for spec in specs):
        print(
            "NOTE: HumanEval is selected but --allow-code-execution was not passed.\n"
            "      Its cases will run and be reported as unscored. That flag lets the\n"
            "      harness execute code written by the model under test — read\n"
            "      evals/datasets/humaneval.py before enabling it.\n"
        )

    client = EvalClient(
        api_base=args.url,
        model=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
        enable_thinking=args.enable_thinking,
        reasoning_effort=args.reasoning_effort,
    )
    if not args.dry_run:
        problem = client.probe(wait_s=args.wait_ready)
        if problem:
            raise SystemExit(
                f"{problem}\n"
                f"Start a server first, e.g.:  bash scripts/serve_local.sh {args.model} --backend llamacpp\n"
                f"If it is still loading, raise --wait-ready (currently {args.wait_ready}s)."
            )

    print(f"Quality evals · model={_model_slug(args.model)}")
    print(f"  endpoint : {args.url}")
    print(f"  evals    : {', '.join(spec.name for spec in specs)}")
    args.token_scale = _token_scale(args.model, args.token_scale)
    if client.reasoning_effort is not None:
        print(f"  effort   : {client.reasoning_effort} (token scale {args.token_scale:g}x)")

    if args.dry_run:
        base = {"timestamp": "", "run_id": "dry", "model_name": args.model,
                "backend": args.backend.upper(), "quant": args.quant}
        build_kwargs: Dict[str, Any] = {
            "seed": args.seed, "allow_fetch": args.fetch,
            "ctx_cap": args.ctx_cap, "repeats": args.repeats,
            "agent_tasks": tuple(args.agent_tasks),
        }
        if args.limit:
            build_kwargs["limit"] = args.limit
        for spec in specs:
            run_eval(spec, client, base, dict(build_kwargs), True, args.verbose, args.token_scale)
        print("\nDry run complete — nothing was sent.")
        return

    csv_path = run_suite(
        model=args.model,
        eval_names=args.evals,
        output_dir=args.output_dir,
        # Agent trajectories are only inspectable afterwards if they were written
        # down. Defaulting this here means running the suite directly captures
        # them too, not just running it through the showdown matrix.
        run_kwargs={"transcript_dir": args.transcript_dir or (args.output_dir / "transcripts")},
        api_base=args.url,
        api_key=args.api_key,
        backend=args.backend,
        quant=args.quant,
        ctx_cap=args.ctx_cap,
        limit=args.limit,
        repeats=args.repeats,
        seed=args.seed,
        allow_fetch=args.fetch,
        allow_code_execution=args.allow_code_execution,
        timeout=args.timeout,
        verbose=args.verbose,
        token_scale=args.token_scale,
        enable_thinking=args.enable_thinking,
        reasoning_effort=args.reasoning_effort,
        agent_tasks=tuple(args.agent_tasks),
    )
    print(f"\nCSV  → {csv_path}")
    print(f"JSON → {csv_path.with_suffix('.json')}")


if __name__ == "__main__":
    main()
