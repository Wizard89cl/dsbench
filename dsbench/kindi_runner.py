"""Lightweight benchmark runner wrapper for Kindi packs (qwen4exp & standard backends)."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
from contextlib import redirect_stdout


DEFAULT_TECH_PROMPT = (
    "Explain in detail how NUMA-aware memory allocation, DDR4 memory channel bandwidth, "
    "and Mixture-of-Experts hot-expert caching interact on dual-socket Xeon servers "
    "running quantized 125B language models with speculative decoding and KV cache limits. "
    "Compare single-socket pinning versus interleaved allocation across QPI links, "
    "and describe how speculative draft heads amortize expert weight reads per step."
)


def _log(msg: str) -> None:
    sys.stderr.write(f"[kindi-bench] {msg}\n")
    sys.stderr.flush()


def _build_prompt_ids(model_path: str, n_prompt: int, prompt_text: str) -> list[int]:
    from kindi.gguf import GGUF
    from kindi.lightning_chat import render
    from kindi.lightning_tokenizer import LightningTokenizer

    tok = LightningTokenizer(GGUF(model_path).kv, user_defined=True)
    text = prompt_text.strip() or DEFAULT_TECH_PROMPT
    rendered = render(model_path, [{"role": "user", "content": text}], enable_thinking=False)
    ids = tok.encode(rendered)
    while len(ids) < n_prompt:
        extra = tok.encode(" " + text)
        if not extra:
            break
        ids.extend(extra)
    return ids[:n_prompt]


def _advise_shards(man: dict) -> None:
    if not hasattr(os, "posix_fadvise"):
        return
    base_dir = os.path.dirname(os.path.abspath(man.get("model_path", "")))
    for shard in man.get("shards") or []:
        p = os.path.join(base_dir, shard.get("file", ""))
        if not os.path.isfile(p):
            continue
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def _run_qwen4exp(man: dict, args: argparse.Namespace) -> int:
    from kindi.__main__ import _setup_gpu_env
    from kindi.qwen4exp_gen import CPUDecode, Engine

    model_path = man["model_path"]
    device = os.environ.get("KINDI_DEVICE", "gpu").lower()
    if device == "cpu" and args.warmup > 0:
        _advise_shards(man)
    if device != "cpu":
        state_dir = os.environ.get("KINDI_STATE_DIR", os.path.expanduser("~/.local/share/kindi"))
        _setup_gpu_env({"state_dir": state_dir})
        eng = Engine(model_path, ctx=args.ctx, log=_log)
    else:
        eng = CPUDecode(model_path, ctx=args.ctx, log=_log)

    ids = _build_prompt_ids(model_path, args.n_prompt, args.prompt_text)

    if args.warmup > 0:
        _log("Warmup pass (prompt + 16 tokens) to heat PLE / kernel caches...")
        w_ids = ids
        if eng.draft_on:
            first = eng.start_drafted(w_ids, 16)
            out = [first]
            while len(out) < 16:
                out.append(eng.step(out[-1]))
            eng.end_drafted()
        else:
            first = eng.prefill(w_ids) if device == "cpu" else eng.prefill(w_ids, 0)
            out = [first]
            while len(out) < 16:
                out.append(eng.step(out[-1]))
        eng.reset()

    print("measuring start", flush=True)
    if eng.draft_on:
        t0 = time.perf_counter()
        first = eng.start_drafted(ids, args.n_gen)
        t_pp = time.perf_counter()
        out = [first]
        while len(out) < args.n_gen:
            out.append(eng.step(out[-1]))
        t_tg = time.perf_counter()
        eng.end_drafted()
    else:
        t0 = time.perf_counter()
        first = eng.prefill(ids) if device == "cpu" else eng.prefill(ids, 0)
        t_pp = time.perf_counter()
        out = [first]
        while len(out) < args.n_gen:
            out.append(eng.step(out[-1]))
        t_tg = time.perf_counter()

    pp_s = max(1e-6, t_pp - t0)
    tg_s = max(1e-6, t_tg - t_pp)
    pp_ts = len(ids) / pp_s
    tg_ts = len(out) / tg_s
    if getattr(eng, "dstats", None):
        _log(f"dstats: {eng.dstats}")
    print(f"prefill {len(ids)} tokens in {pp_s * 1000.0:.2f} ms -> {pp_ts:.2f} tok/s", flush=True)
    print(f"decode {len(out)} tokens in {tg_s * 1000.0:.2f} ms -> {tg_ts:.2f} tok/s", flush=True)
    return 0


def _run_standard_bench(pack: str, args: argparse.Namespace) -> int:
    from kindi import config as C
    from kindi.__main__ import _setup_gpu_env
    from kindi.bench import run as bench_run

    cfg = C.load(None)
    cfg["pack"] = pack
    cfg["ctx"] = args.ctx
    _setup_gpu_env(cfg)

    print("measuring start", flush=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = bench_run(cfg, log=lambda msg: (buf.write(msg + "\n"), _log(msg)))
    text = buf.getvalue()
    if rc != 0:
        sys.stderr.write(text)
        return int(rc)

    pp_ts: float | None = None
    tg_ts: float | None = None
    pp_m = re.search(r"prompt reading:\s+([\d.]+)\s+tokens/s", text)
    tg_m = re.search(r"generation\s+\([^)]+\)\s+at position\s+\d+:\s+([\d.]+)\s+tokens/s", text)
    if pp_m and tg_m:
        pp_ts = float(pp_m.group(1))
        tg_ts = float(tg_m.group(1))
    else:
        ctx_m = re.search(r"context\s+\d+:\s+read\s+([\d.]+)\s+tokens/s,\s*write\s+([\d.]+)\s+tokens/s", text)
        if ctx_m:
            pp_ts = float(ctx_m.group(1))
            tg_ts = float(ctx_m.group(2))

    if pp_ts is None or tg_ts is None or pp_ts <= 0 or tg_ts <= 0:
        _log("kindi bench output did not contain valid prefill/decode metrics")
        return 2

    print(f"prefill {args.n_prompt} tokens in {(args.n_prompt / pp_ts) * 1000.0:.2f} ms -> {pp_ts:.2f} tok/s", flush=True)
    print(f"decode {args.n_gen} tokens in {(args.n_gen / tg_ts) * 1000.0:.2f} ms -> {tg_ts:.2f} tok/s", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="dsbench wrapper for Kindi packs")
    parser.add_argument("--pack", required=True, help="Path to Kindi pack directory")
    parser.add_argument("--n-prompt", type=int, default=57, help="Prompt tokens")
    parser.add_argument("--n-gen", type=int, default=200, help="Generated tokens")
    parser.add_argument("--ctx", type=int, default=4096, help="Context size")
    parser.add_argument("--warmup", type=int, default=1, help="Run warmup pass (1=yes, 0=no)")
    parser.add_argument("--prompt-text", default="", help="Optional custom prompt text")
    args = parser.parse_args(argv)
    if args.n_prompt <= 0:
        raise SystemExit("--n-prompt must be > 0")

    manifest_path = os.path.join(args.pack, "kindi_pack.json")
    if not os.path.isfile(manifest_path):
        raise SystemExit(f"kindi_pack.json not found in {args.pack}")

    with open(manifest_path, encoding="utf-8") as fh:
        man = json.load(fh)

    if man.get("backend") == "kindi_qwen4exp":
        return _run_qwen4exp(man, args)
    return _run_standard_bench(args.pack, args)


if __name__ == "__main__":
    raise SystemExit(main())
