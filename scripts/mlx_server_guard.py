"""Run `mlx_lm.server` so a dead generation worker kills the process.

`mlx_lm.server` can survive its own generation thread dying: the HTTP server
keeps answering `/v1/models` while no request can ever complete. A supervising
parent that treats a reachable port as a healthy runtime will then wait
forever on a server that cannot generate.

Exiting on that failure lets the parent process restart the server or report the error.

Selected with `serve_local.sh --fatal-worker`. Without that flag nothing here
runs and the built command is unchanged.

`mlx_vlm.server` keeps going after an ordinary generation exception: it reports
the error to the waiting client and its worker stays up, so that case needs no
help. A failure its handler does not catch still ends the worker, and `/v1/models`
keeps answering while every request waits forever (measured 2026-11-01). The
wrapper `mlx_vlm_server.py` installs the same hook for that. A thread ended by
`SystemExit` reaches no hook on either server.

In MLX 0.32.0 the compiled sampler captured `mx.random.state`
on the import thread and every temperature > 0 request decoded identically.
Verified absent on the core runtime (mlx 0.32.2, mlx-lm 0.31.3) on 2026-09-21,
both by probing the sampler directly and by five identical temperature-0.7
requests against a live Qwen3.8-27B-oQ4 server, which returned four distinct
completions.
"""
from __future__ import annotations

import os
import runpy
import sys
import threading


MLX_LM_WORKER = (("mlx_lm.server", "__main__"), "_generate")
MLX_VLM_WORKER = (("mlx_vlm.server.generation",), "_run")


def exit_when_worker_dies(modules: tuple[str, ...], function: str) -> None:
    """Exit the process when the named generation thread raises.

    Any other thread keeps Python's default behaviour: killing the process on
    an unrelated failure would make it look like a dead runtime.
    """

    def worker_failed(args) -> None:
        threading.__excepthook__(args)
        traceback = args.exc_traceback
        while traceback is not None:
            frame = traceback.tb_frame
            if (
                frame.f_globals.get("__name__") in modules
                and frame.f_code.co_name == function
            ):
                print(
                    "serve_local.sh: generation worker crashed; exiting so the "
                    "supervising process can observe the failure.",
                    file=sys.stderr,
                    flush=True,
                )
                os._exit(1)
            traceback = traceback.tb_next

    threading.excepthook = worker_failed


def main() -> None:
    exit_when_worker_dies(*MLX_LM_WORKER)
    runpy.run_module("mlx_lm.server", run_name="__main__")


if __name__ == "__main__":
    main()
