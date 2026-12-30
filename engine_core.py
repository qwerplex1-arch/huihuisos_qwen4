import asyncio
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator

BASE_DIR = Path(r"A:\qwen4-turbo")
PRESETS_PATH = BASE_DIR / "presets.json"
DEFAULT_ENGINE = r"A:\PolyStrata\strata-poly.exe"
DEFAULT_ROCM_BIN = r"A:\PolyStrata\rocm\bin"
DEFAULT_MODEL = r"A:\llama-vulkan\models\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"

HIGH_PRIORITY_CLASS = 0x00000080


@dataclass
class GenStats:
    generated: int = 0
    prompt_tokens: int = 0
    prompt_ms: float = 0.0
    decode_ms: float = 0.0
    ttft_ms: float = 0.0
    finish: str = "stop"
    drafts_accepted: int = 0
    drafts_offered: int = 0
    reused: int = 0
    hits: int = 0
    lookups: int = 0
    gen_tok_s: float = 0.0
    prompt_tok_s: float = 0.0
    vram_hit_pct: float = 0.0
    draft_accept_pct: float = 0.0
    wall_ms: float = 0.0
    preset: str = "turbo"
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "generated": self.generated,
            "prompt_tokens": self.prompt_tokens,
            "prompt_ms": round(self.prompt_ms, 1),
            "decode_ms": round(self.decode_ms, 1),
            "ttft_ms": round(self.ttft_ms, 1),
            "finish": self.finish,
            "drafts_accepted": self.drafts_accepted,
            "drafts_offered": self.drafts_offered,
            "reused": self.reused,
            "hits": self.hits,
            "lookups": self.lookups,
            "gen_tok_s": round(self.gen_tok_s, 2),
            "prompt_tok_s": round(self.prompt_tok_s, 2),
            "vram_hit_pct": round(self.vram_hit_pct, 1),
            "draft_accept_pct": round(self.draft_accept_pct, 1),
            "wall_ms": round(self.wall_ms, 1),
            "preset": self.preset,
        }


def load_presets() -> dict:
    if PRESETS_PATH.exists():
        return json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    return {
        "default": "turbo",
        "model": DEFAULT_MODEL,
        "engine": DEFAULT_ENGINE,
        "rocm_bin": DEFAULT_ROCM_BIN,
        "presets": {
            "turbo": {
                "label": "TURBO",
                "description": "Max speed tuned for RX 7600 + R7 5700X",
                "args": [
                    "--kv", "q4_0",
                    "--no-graphs",
                    "--ram-experts-mib", "-1",
                    "--max-vram-mib", "5900",
                    "--expert-swaps", "16",
                    "--threads", "12",
                    "--expert-profile", r"A:\qwen4-turbo\profiles\qwen4-rx7600.prof",
                ],
                "env": {
                    "STRATA_WDDM_OTHERS": "0",
                    "STRATA_WDDM_MARGIN_MIB": "384",
                    "STRATA_POLY_BELL": "0",
                    "DEBUG_HIP_DYNAMIC_QUEUES": "0",
                    "STRATA_POLY_CPU_SPIN_US": "200",
                },
            },
            "lossless": {
                "label": "LOSSLESS",
                "description": "100% exact target weights and routing",
                "args": [
                    "--kv", "q4_0",
                    "--no-graphs",
                    "--ram-experts-mib", "-1",
                    "--max-vram-mib", "5900",
                    "--expert-swaps", "16",
                    "--threads", "12",
                    "--expert-profile", r"A:\qwen4-turbo\profiles\qwen4-rx7600.prof",
                ],
                "env": {
                    "STRATA_WDDM_OTHERS": "0",
                    "STRATA_WDDM_MARGIN_MIB": "384",
                    "STRATA_POLY_BELL": "0",
                    "DEBUG_HIP_DYNAMIC_QUEUES": "0",
                    "STRATA_POLY_CPU_SPIN_US": "200",
                },
            },
        },
    }


def _set_high_priority(proc: subprocess.Popen) -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        handle = int(proc._handle)  # type: ignore[attr-defined]
        ctypes.windll.kernel32.SetPriorityClass(handle, HIGH_PRIORITY_CLASS)
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass


def build_sampling_keys(
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    repetition_penalty: float | None = None,
    frequency_penalty: float | None = None,
    presence_penalty: float | None = None,
    penalty_last_n: int | None = None,
    seed: int | None = None,
) -> str:
    keys = ""
    if isinstance(temperature, (int, float)) and float(temperature) > 0.0:
        keys += f" temperature={float(temperature)!r}"
    if isinstance(top_p, (int, float)) and 0.0 < float(top_p) < 1.0:
        keys += f" top_p={float(top_p)!r}"
    if isinstance(top_k, int) and not isinstance(top_k, bool) and top_k >= 0:
        tk = top_k if 1 <= top_k <= 64 else 64
        keys += f" top_k={tk}"
    if isinstance(min_p, (int, float)) and 0.0 < float(min_p) <= 1.0:
        keys += f" min_p={float(min_p)!r}"
    rp_on = isinstance(repetition_penalty, (int, float)) and float(repetition_penalty) != 1.0
    pf_on = isinstance(frequency_penalty, (int, float)) and float(frequency_penalty) != 0.0
    pp_on = isinstance(presence_penalty, (int, float)) and float(presence_penalty) != 0.0
    if rp_on:
        keys += f" penalty_repeat={float(repetition_penalty)!r}"
    if pf_on:
        keys += f" penalty_freq={float(frequency_penalty)!r}"
    if pp_on:
        keys += f" penalty_present={float(presence_penalty)!r}"
    if rp_on or pf_on or pp_on:
        pln = penalty_last_n if (isinstance(penalty_last_n, int) and penalty_last_n > 0) else 64
        keys += f" penalty_last_n={pln}"
    if isinstance(seed, int) and seed > 0:
        keys += f" seed={seed}"
    return keys


class StrataServeEngine:
    """Supervises A:\\PolyStrata\\strata-poly.exe --serve over stdin/stdout line protocol."""

    def __init__(self, preset_name: str | None = None):
        self.cfg = load_presets()
        self.preset_name = preset_name or self.cfg.get("default", "turbo")
        if self.preset_name not in self.cfg["presets"]:
            self.preset_name = next(iter(self.cfg["presets"]))

        self.proc: subprocess.Popen | None = None
        self.info: dict = {}
        self.cstat: dict = {}
        self.bin_tok: bool = False
        self.ready: bool = False
        self.last_stats: GenStats | None = None
        self.history: deque[GenStats] = deque(maxlen=32)
        self.lock = asyncio.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=60)
        self._stderr_thread: threading.Thread | None = None
        self._load_s: float = 0.0
        self._vram_slots: int = 0
        self._total_experts: int = 10496

    @property
    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def available_presets(self) -> dict:
        return {
            name: {
                "label": p.get("label", name.upper()),
                "description": p.get("description", ""),
            }
            for name, p in self.cfg["presets"].items()
        }

    def start(self, preset_name: str | None = None) -> None:
        self.stop()
        self.cfg = load_presets()
        if preset_name:
            if preset_name not in self.cfg["presets"]:
                raise ValueError(f"Unknown preset: {preset_name}")
            self.preset_name = preset_name

        preset = self.cfg["presets"][self.preset_name]
        engine_exe = self.cfg.get("engine", DEFAULT_ENGINE)
        rocm_bin = self.cfg.get("rocm_bin", DEFAULT_ROCM_BIN)
        model_path = self.cfg.get("model", DEFAULT_MODEL)

        env = os.environ.copy()
        env["PATH"] = f"{rocm_bin};{Path(engine_exe).parent};" + env.get("PATH", "")
        env["HF_HOME"] = str(BASE_DIR / "hf_cache")
        for k, v in preset.get("env", {}).items():
            env[str(k)] = str(v)

        cmd = [engine_exe, "--model", model_path] + list(preset.get("args", [])) + ["--serve"]
        print(f"[engine] starting preset={self.preset_name}: {' '.join(cmd)}", flush=True)
        t0 = time.perf_counter()

        creationflags = 0
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NO_WINDOW

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=env,
            creationflags=creationflags,
        )
        _set_high_priority(self.proc)

        self._stderr_tail.clear()
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

        self.info = {}
        self.cstat = {}
        self.ready = False

        # Wait for INFO and READY lines
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = "\n".join(self._stderr_tail)
                raise RuntimeError(f"strata-poly exited early (rc={self.proc.returncode}):\n{tail}")
            raw = self.proc.stdout.readline()  # type: ignore[union-attr]
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("INFO "):
                for tok in line[5:].split():
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        self.info[k] = v
                self.bin_tok = self.info.get("bin_tok") == "1"
                self._vram_slots = int(self.info.get("expert_slots", 0) or 0)
                self._total_experts = int(self.info.get("experts", 10496) or 10496)
            elif line.startswith("READY "):
                self.ready = True
                self._load_s = round(time.perf_counter() - t0, 2)
                print(
                    f"[engine] READY in {self._load_s}s | preset={self.preset_name} | "
                    f"slots={self._vram_slots}/{self._total_experts} | ctx={self.info.get('context')}",
                    flush=True,
                )
                return
            elif line.startswith("ERR ") or line.startswith("FATAL "):
                raise RuntimeError(f"strata-poly startup error: {line}")

        self.stop()
        raise TimeoutError("strata-poly timed out waiting for READY")

    def _drain_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for raw in iter(self.proc.stderr.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                self._stderr_tail.append(line)
                if any(k in line for k in ("loaded in", "pressure guard", "cold T-MAC", "DMTP", "DFlash", "error", "FATAL")):
                    print(f"[strata] {line}", flush=True)

    def stop(self) -> None:
        if self.proc is None:
            return
        proc = self.proc
        self.proc = None
        self.ready = False
        if proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b"QUIT\n")
                    proc.stdin.flush()
                proc.wait(timeout=8)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
        print("[engine] stopped cleanly.", flush=True)

    def _send_gen_cmd(
        self,
        max_new: int,
        keys: str,
        prompt_ids: list[int],
        embeddings_path: str | None = None,
    ) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        cmd = "GENI" if embeddings_path else "GEN"
        emb_part = f" {embeddings_path}" if embeddings_path else ""
        if self.bin_tok and len(prompt_ids) >= 64:
            header = f"{cmd} {int(max_new)}{keys}{emb_part} bin={len(prompt_ids)}\n".encode("ascii")
            payload = struct.pack(f"<{len(prompt_ids)}i", *[int(t) for t in prompt_ids])
            self.proc.stdin.write(header + payload)
        else:
            ids_str = ",".join(str(int(t)) for t in prompt_ids)
            line = f"{cmd} {int(max_new)}{keys}{emb_part} {ids_str}\n".encode("ascii")
            self.proc.stdin.write(line)
        self.proc.stdin.flush()

    def _parse_done(self, line: str, t0: float, first_tok_t: float | None, reused_seen: int) -> GenStats:
        f = line.split()
        gen = int(f[1])
        ptok = int(f[2])
        p_ms = float(f[3])
        d_ms = float(f[4])
        finish = f[5]
        acc = int(f[6]) if len(f) >= 9 else 0
        off = int(f[7]) if len(f) >= 9 else 0
        reused = int(f[8]) if len(f) >= 9 else reused_seen
        hits = int(f[9]) if len(f) >= 11 else 0
        lookups = int(f[10]) if len(f) >= 11 else 0

        wall_ms = (time.perf_counter() - t0) * 1000.0
        ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else p_ms
        gen_tps = (gen / (d_ms / 1000.0)) if d_ms > 0 else 0.0
        new_ptok = max(1, ptok - reused) if ptok > reused else ptok
        prompt_tps = (new_ptok / (p_ms / 1000.0)) if p_ms > 0 else 0.0
        vram_hit_pct = (100.0 * hits / lookups) if lookups > 0 else 0.0
        draft_pct = (100.0 * acc / off) if off > 0 else 0.0

        st = GenStats(
            generated=gen,
            prompt_tokens=ptok,
            prompt_ms=p_ms,
            decode_ms=d_ms,
            ttft_ms=ttft_ms,
            finish=finish,
            drafts_accepted=acc,
            drafts_offered=off,
            reused=reused,
            hits=hits,
            lookups=lookups,
            gen_tok_s=gen_tps,
            prompt_tok_s=prompt_tps,
            vram_hit_pct=vram_hit_pct,
            draft_accept_pct=draft_pct,
            wall_ms=wall_ms,
            preset=self.preset_name,
        )
        self.last_stats = st
        self.history.append(st)
        return st

    async def stream_generate(
        self,
        prompt_ids: list[int],
        max_new: int = 512,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        penalty_last_n: int | None = None,
        seed: int | None = None,
        embeddings_path: str | None = None,
        image_pad: int | None = None,
    ) -> AsyncIterator[tuple[str, object]]:
        """Yields ('token', int_id) and finally ('done', GenStats)."""
        async with self.lock:
            if not self.is_running:
                raise RuntimeError("Engine process is not running")

            loop = asyncio.get_running_loop()
            q: asyncio.Queue[tuple[str, object]] = asyncio.Queue()
            keys = build_sampling_keys(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                penalty_last_n=penalty_last_n,
                seed=seed,
            )
            if embeddings_path and image_pad is not None:
                keys += f" image_pad={int(image_pad)}"

            def _worker() -> None:
                t0 = time.perf_counter()
                first_tok_t: float | None = None
                reused_seen = 0
                try:
                    self._send_gen_cmd(max_new, keys, prompt_ids, embeddings_path=embeddings_path)
                    assert self.proc is not None and self.proc.stdout is not None
                    while True:
                        raw = self.proc.stdout.readline()
                        if not raw:
                            loop.call_soon_threadsafe(q.put_nowait, ("error", RuntimeError("engine stdout EOF")))
                            return
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        if line.startswith("T "):
                            if first_tok_t is None:
                                first_tok_t = time.perf_counter()
                            tid = int(line[2:])
                            loop.call_soon_threadsafe(q.put_nowait, ("token", tid))
                        elif line.startswith("DONE "):
                            st = self._parse_done(line, t0, first_tok_t, reused_seen)
                            loop.call_soon_threadsafe(q.put_nowait, ("done", st))
                            return
                        elif line.startswith("RESUME "):
                            try:
                                reused_seen = int(line.split()[1])
                            except Exception:
                                pass
                        elif line.startswith("CSTAT "):
                            for tok in line[6:].split():
                                if "=" in tok:
                                    k, v = tok.split("=", 1)
                                    self.cstat[k] = v
                            if "expert_slots" in self.cstat:
                                self._vram_slots = int(self.cstat["expert_slots"])
                        elif line.startswith("ERR ") or line.startswith("FATAL "):
                            loop.call_soon_threadsafe(q.put_nowait, ("error", RuntimeError(line)))
                            return
                        elif line.startswith("READY "):
                            self.ready = True
                except Exception as exc:
                    loop.call_soon_threadsafe(q.put_nowait, ("error", exc))

            t = threading.Thread(target=_worker, daemon=True)
            t.start()

            while True:
                kind, val = await q.get()
                if kind == "error":
                    raise val  # type: ignore[misc]
                yield (kind, val)
                if kind == "done":
                    t.join(timeout=2.0)
                    return

    async def switch_preset(self, preset_name: str) -> dict:
        async with self.lock:
            if preset_name not in self.cfg["presets"]:
                raise ValueError(f"Unknown preset: {preset_name}")
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.start, preset_name)
            return self.get_stats()

    def get_stats(self) -> dict:
        avg_gen = 0.0
        avg_hit = 0.0
        avg_acc = 0.0
        if self.history:
            avg_gen = sum(s.gen_tok_s for s in self.history) / len(self.history)
            avg_hit = sum(s.vram_hit_pct for s in self.history) / len(self.history)
            avg_acc = sum(s.draft_accept_pct for s in self.history) / len(self.history)
        return {
            "running": self.is_running,
            "ready": self.ready,
            "active_preset": self.preset_name,
            "presets": self.available_presets(),
            "load_s": self._load_s,
            "context": int(self.info.get("context", 8192) or 8192),
            "expert_slots": self._vram_slots,
            "total_experts": self._total_experts,
            "expert_cache_mib": int(self.cstat.get("expert_cache_mib", self.info.get("expert_cache_mib", 0)) or 0),
            "requests_completed": len(self.history),
            "avg_gen_tok_s": round(avg_gen, 2),
            "avg_vram_hit_pct": round(avg_hit, 1),
            "avg_draft_accept_pct": round(avg_acc, 1),
            "last": self.last_stats.to_dict() if self.last_stats else None,
        }
