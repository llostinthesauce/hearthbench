#!/usr/bin/env python3
"""
bench_llamacpp_raw.py — Benchmark GGUF models via llama-bench (raw throughput).

Measures prompt_tps and gen_tps directly from llama-bench (Metal backend).
No API overhead — fastest possible measurement.

Usage:
  python3 scripts/bench_llamacpp_raw.py --model ~/path/to/model.gguf
  python3 scripts/bench_llamacpp_raw.py --model model.gguf --passes micro,normal --dry-run
  python3 scripts/bench_llamacpp_raw.py --config configs/models.local.json --all
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

FIELDS = [
    "timestamp", "run_id", "model_name", "backend", "pass_name",
    "ctx_cap", "ctx_used", "prompt_tokens", "gen_tokens",
    "prompt_tps", "gen_tps", "ttft_s", "peak_mem_pct", "status",
    "quant", "concurrency", "mtp", "draft_tokens", "draft_accepted_tokens",
    "draft_accept_rate", "token_count_method", "generated_text", "ctx_clamp",
    "bench_binary", "build_number", "build_commit", "decode_depth",
]

MAX_GEN_TPS = 300.0
DEFAULT_COOLDOWN = 30

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import model_registry
import local_config
from model_policy import resolve_policy
from prompts import PASSES
from benchmark_csv import append_measurement, context_clamp
import memutil


def _safe_model_cap_ctx(model_size_gb: float, ctx_cap: int, mem_guard_pct: float = 80.0, architecture: str = "dense") -> int:
    total_gb = memutil.virtual_memory().total / (1024 ** 3)
    avail_gb = total_gb * (mem_guard_pct / 100.0) - model_size_gb - 2.0
    if avail_gb <= 0:
        return 0
    if architecture == "moe":
        kv_per_token_bytes = 20_000
    else:
        kv_per_token_bytes = model_size_gb * 25_000
    max_ctx = int(avail_gb * (1024 ** 3) / kv_per_token_bytes)
    return min(max_ctx, ctx_cap)


class MemSampler:
    def __init__(self):
        self.peak = memutil.virtual_memory().percent
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
    def _loop(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, memutil.virtual_memory().percent)
            time.sleep(0.1)
    def start(self): self._t.start()
    def stop(self) -> float:
        self._stop.set(); self._t.join(timeout=2)
        return round(self.peak, 1)


def _measure(binary: Path, model: str, prompt: int, generate: int, depth: int) -> dict:
    args = [str(binary), "-m", model, "-p", str(prompt), "-n", str(generate),
            "-d", str(depth), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
            "-b", "512", "-r", "1", "--output", "json"]
    proc = subprocess.run(args, capture_output=True, text=True, check=False,
                          timeout=max(600, generate * 4))
    if proc.returncode:
        raise RuntimeError(f"rc{proc.returncode}")
    rows = [row for row in json.loads(proc.stdout)
            if (row["n_prompt"], row["n_gen"], row["n_depth"]) == (prompt, generate, depth)]
    if len(rows) != 1 or not rows[0].get("build_commit") or rows[0].get("build_number") is None:
        raise ValueError("missing requested llama-bench workload or build identity")
    return rows[0]


def run_benchmark(model_path: str, passes: list[dict], output_dir: Path,
                  ctx_cap: int = 131072, model_size_gb: float = 0,
                  quant: str = "?", cooldown: int = DEFAULT_COOLDOWN,
                  mem_guard: float = 80.0, dry_run: bool = False,
                  architecture: str = "dense", *, variant_binary: str = "") -> Path:
    model_name = Path(model_path).name
    run_id = str(uuid.uuid4())[:8]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = output_dir / f"llamacpp_raw_{model_name.replace('.gguf','')}_{ts}.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    config = local_config.load_config()
    policy = resolve_policy(model_path, "llamacpp")
    family = policy["family_id"]
    server = local_config.llamacpp_server_binary(config, family, variant_binary)
    binary = server.with_name("llama-bench") if server else Path("llama-bench")
    allocation = local_config.llamacpp_model_settings(config, family).get("context_tokens")
    ctx_cap = min(ctx_cap, allocation or policy["declared_context"] or ctx_cap)

    for i, p in enumerate(passes):
        raw_ctx = p["ctx"]
        if raw_ctx == -1:
            raw_ctx = _safe_model_cap_ctx(model_size_gb, ctx_cap, mem_guard, architecture)
            if raw_ctx == 0:
                append_measurement(out_csv, FIELDS, {"timestamp": datetime.now().isoformat(), "run_id": run_id,
                    "model_name": model_name, "backend": "LLAMACPP_RAW", "pass_name": p["id"],
                    "ctx_cap": ctx_cap, "ctx_used": 0, "prompt_tokens": 0, "gen_tokens": 0,
                    "prompt_tps": 0.0, "gen_tps": 0.0, "peak_mem_pct": round(memutil.virtual_memory().percent, 1),
                    "status": "skipped_kv_oom", "quant": quant, "concurrency": 1, "mtp": "off",
                    "draft_tokens": 0, "draft_accepted_tokens": 0, "draft_accept_rate": 0.0, "token_count_method": "none"})
                continue
        elif architecture == "dense" and model_size_gb > 20.0 and raw_ctx > 0:
            safe_ctx = _safe_model_cap_ctx(model_size_gb, ctx_cap, mem_guard, architecture)
            if 0 < safe_ctx < raw_ctx:
                raw_ctx = safe_ctx
        ctx_used = min(raw_ctx, ctx_cap)
        ctx_clamp = context_clamp(ctx_cap if p["ctx"] == -1 else p["ctx"], ctx_used)
        gen_tokens = min(p["gen_tokens"], ctx_cap)
        decode_depth = min(ctx_used, ctx_cap - gen_tokens)

        if dry_run:
            print(f"  [DRY RUN] {binary} {p['id']}: prefill={ctx_used} decode_depth={decode_depth} gen={gen_tokens}")
            continue

        mem_pct = memutil.virtual_memory().percent
        if mem_pct >= mem_guard:
            append_measurement(out_csv, FIELDS, {"timestamp": datetime.now().isoformat(), "run_id": run_id,
                "model_name": model_name, "backend": "LLAMACPP_RAW", "pass_name": p["id"],
                "ctx_cap": ctx_cap, "ctx_used": ctx_used, "prompt_tokens": 0, "gen_tokens": 0,
                "prompt_tps": 0.0, "gen_tps": 0.0, "peak_mem_pct": round(mem_pct, 1),
                "status": f"skipped_mem_{mem_pct:.0f}pct", "ctx_clamp": ctx_clamp, "quant": quant, "concurrency": 1, "mtp": "off",
                "draft_tokens": 0, "draft_accepted_tokens": 0, "draft_accept_rate": 0.0, "token_count_method": "none"})
            print(f"  SKIP {p['id']}: mem {mem_pct:.0f}%")
            continue

        sampler = MemSampler(); sampler.start()
        prompt_tps = gen_tps = 0.0; prompt_tokens_out = ctx_used
        build = {}
        try:
            prefill = _measure(binary, model_path, ctx_used, 0, 0)
            generate = _measure(binary, model_path, 0, gen_tokens, decode_depth)
            build = {key: prefill[key] for key in ("build_number", "build_commit")}
            if any(generate[key] != value for key, value in build.items()):
                raise ValueError("llama-bench build changed between measurements")
            prompt_tps, gen_tps = float(prefill["avg_ts"]), float(generate["avg_ts"])
            status = "ok"
        except subprocess.TimeoutExpired:
            status = "timeout"
        except Exception as exc:
            status = f"error:{exc}"
        finally:
            peak = sampler.stop()

        if status == "ok" and gen_tps > MAX_GEN_TPS:
            gen_tps = 0.0; status = "warn_bogus_tps"
        elif status == "ok" and not (prompt_tps > 0 and gen_tps > 0):
            status = "missing_throughput"

        token_count_method = "llama_bench_native" if status == "ok" else "none"

        append_measurement(out_csv, FIELDS, {"timestamp": datetime.now().isoformat(), "run_id": run_id,
            "model_name": model_name, "backend": "LLAMACPP_RAW", "pass_name": p["id"],
            "ctx_cap": ctx_cap, "ctx_used": ctx_used, "prompt_tokens": prompt_tokens_out,
            "gen_tokens": gen_tokens, "prompt_tps": round(prompt_tps, 2),
            "gen_tps": round(gen_tps, 2), "ttft_s": 0.0, "peak_mem_pct": peak,
            "status": status, "ctx_clamp": ctx_clamp, "quant": quant, "concurrency": 1, "mtp": "off",
            "draft_tokens": 0, "draft_accepted_tokens": 0, "draft_accept_rate": 0.0, "token_count_method": token_count_method,
            "bench_binary": str(binary), "decode_depth": decode_depth, **build})

        ok = status == "ok"
        print(f"  {'OK' if ok else 'FAIL'} {p['id']}: p {prompt_tps:.0f} · g {gen_tps:.1f} t/s · mem {peak:.0f}%")
        if i < len(passes) - 1: time.sleep(cooldown)

    print(f"  CSV → {out_csv}")
    return out_csv


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark GGUF models via llama-bench")
    ap.add_argument("--model", type=str, help="Path to GGUF model file")
    ap.add_argument("--config", type=Path, default=model_registry.DEFAULT_CONFIG, help="Path to generated local model registry")
    ap.add_argument("--all", action="store_true", help="Run all GGUF models in config")
    ap.add_argument("--output-dir", type=Path, default=Path("results/llamacpp_raw"))
    ap.add_argument("--passes", nargs="+", default=["micro", "normal", "high", "max"],
                    choices=["micro", "normal", "high", "max"])
    ap.add_argument("--cooldown", type=int, default=DEFAULT_COOLDOWN)
    ap.add_argument("--mem-guard", type=float, default=80.0)
    ap.add_argument("--quant", type=str, default="?", help="Quant label for CSV")
    ap.add_argument("--ctx-cap", type=int, default=131072)
    ap.add_argument("--architecture", choices=["dense", "moe"], default="dense",
                    help="Architecture hint for ctx clamping (dense models clamp pass_3_high)")
    ap.add_argument("--dry-run", action="store_true")

    args = ap.parse_args()
    selected_passes = [p for p in PASSES if p["id"].split("_")[2] in args.passes]

    models = []
    if args.config and args.all:
        for row in model_registry.iter_models(args.config):
            if row["backend"] != "llamacpp" or not row["exists"]:
                continue
            path = row["path"]
            gb = Path(path).stat().st_size / (1024**3)
            models.append((path, row["ctx_cap"], gb, row.get("quant", "?"), row.get("architecture", "dense"), row.get("server_binary", "")))
    elif args.model:
        path = os.path.expanduser(args.model)
        if Path(path).exists():
            gb = Path(path).stat().st_size / (1024**3)
            rows = model_registry.iter_models(args.config) if args.config.is_file() else []
            binary = next((row.get("server_binary", "") for row in rows
                           if row["backend"] == "llamacpp" and Path(row["path"]).resolve() == Path(path).resolve()), "")
            models.append((path, args.ctx_cap, gb, args.quant, args.architecture, binary))
        else:
            print(f"Model not found: {path}")
            sys.exit(1)
    else:
        ap.print_help()
        return

    for path, ctx_cap, size_gb, quant, arch, binary in models:
        print(f"\n=== {Path(path).name} ({arch}) ===")
        run_benchmark(path, selected_passes, args.output_dir, ctx_cap, size_gb, quant,
                      args.cooldown, args.mem_guard, args.dry_run, arch, variant_binary=binary)


if __name__ == "__main__":
    main()
