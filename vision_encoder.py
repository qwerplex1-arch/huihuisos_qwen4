import base64
import hashlib
import io
import os
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict, deque
from pathlib import Path

from PIL import Image

BASE_DIR = Path(r"A:\qwen4-turbo")
DEFAULT_VISION_EXE = r"A:\PolyStrata\strata-vision.exe"
DEFAULT_MMPROJ = r"A:\llama-vulkan\models\mmproj-F16.gguf"
DEFAULT_MODEL = r"A:\llama-vulkan\models\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
DEFAULT_WORK_DIR = BASE_DIR / "vision_tmp"
MAX_CACHE_ENTRIES = 32

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


def _load_source_bytes(source: str) -> bytes:
    if not source:
        raise ValueError("Empty image source")
    if source.startswith("data:"):
        header, sep, payload = source.partition(",")
        if not sep:
            raise ValueError("Malformed data URL for image")
        if ";base64" in header.lower():
            return base64.b64decode(payload)
        return payload.encode("utf-8")
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"User-Agent": "qwen4-turbo/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read()
    path = Path(source)
    if path.is_file():
        return path.read_bytes()
    raise ValueError(f"Unsupported or missing image source: {source[:120]}")


def _normalize_image_bytes(raw: bytes) -> bytes:
    if not raw:
        raise ValueError("Image payload is empty")
    if raw.startswith(PNG_MAGIC) or raw.startswith(JPEG_MAGIC):
        return raw
    # Convert WebP, BMP, TIFF, GIF, etc. to PNG for stb_image compatibility
    with Image.open(io.BytesIO(raw)) as img:
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


class StrataVisionEncoder:
    """Supervises CPU-only strata-vision.exe (zero VRAM usage) over stdin/stdout."""

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.vision_exe = str(cfg.get("vision_exe", DEFAULT_VISION_EXE))
        self.mmproj = str(cfg.get("mmproj", DEFAULT_MMPROJ))
        self.model = str(cfg.get("model", DEFAULT_MODEL))
        self.threads = int(cfg.get("vision_threads", 10) or 10)
        self.max_tokens = int(cfg.get("vision_max_tokens", 384) or 384)
        self.work_dir = Path(cfg.get("vision_tmp", DEFAULT_WORK_DIR))

        self.proc: subprocess.Popen | None = None
        self.ready: bool = False
        self.n_embd: int = 0
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[Path, int]] = OrderedDict()
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._stderr_thread: threading.Thread | None = None

    @property
    def available(self) -> bool:
        return (
            Path(self.vision_exe).is_file()
            and Path(self.mmproj).is_file()
            and Path(self.model).is_file()
        )

    @property
    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and self.ready

    def _ensure_work_dir(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def _drain_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for raw in iter(self.proc.stderr.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                self._stderr_tail.append(line)
                if any(k in line.lower() for k in ("loaded in", "warmed", "error", "err", "fail")):
                    print(f"[vision] {line}", flush=True)

    def _start_locked(self) -> None:
        if self.is_running:
            return
        self._stop_proc_locked()
        if not self.available:
            raise RuntimeError(
                f"Vision files missing: exe={self.vision_exe} mmproj={self.mmproj} model={self.model}"
            )
        self._ensure_work_dir()
        cmd = [
            self.vision_exe,
            "--mmproj", self.mmproj,
            "--model", self.model,
            "--threads", str(self.threads),
            "--max-tokens", str(self.max_tokens),
        ]
        print(f"[vision] starting CPU encoder: {' '.join(cmd)}", flush=True)
        t0 = time.perf_counter()

        creationflags = 0
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NO_WINDOW

        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.work_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=creationflags,
        )
        self._stderr_tail.clear()
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = "\n".join(self._stderr_tail)
                raise RuntimeError(f"strata-vision exited early (rc={self.proc.returncode}):\n{tail}")
            raw = self.proc.stdout.readline()  # type: ignore[union-attr]
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("READY"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    self.n_embd = int(parts[1])
                self.ready = True
                elapsed = time.perf_counter() - t0
                print(f"[vision] READY in {elapsed:.2f}s (n_embd={self.n_embd}, CPU threads={self.threads})", flush=True)
                return
            if line.startswith("ERR"):
                tail = "\n".join(self._stderr_tail)
                self._stop_proc_locked()
                raise RuntimeError(f"strata-vision failed to start: {line}\n{tail}")

        self._stop_proc_locked()
        raise TimeoutError("strata-vision timed out waiting for READY")

    def _stop_proc_locked(self) -> None:
        if self.proc is None:
            self.ready = False
            return
        proc = self.proc
        self.proc = None
        self.ready = False
        if proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b"QUIT\n")
                    proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass

    def encode_image(self, source: str) -> tuple[Path, int]:
        """Encodes one image source into a cached .sve embedding file. Returns (sve_path, n_tokens)."""
        raw = _load_source_bytes(source)
        data = _normalize_image_bytes(raw)
        digest = hashlib.sha256(data).hexdigest()
        stem = digest[:24]

        with self._lock:
            self._ensure_work_dir()
            cached = self._cache.get(digest)
            if cached is not None:
                sve_path, n_tokens = cached
                if sve_path.is_file():
                    self._cache.move_to_end(digest)
                    return (sve_path, n_tokens)
                self._cache.pop(digest, None)

            self._start_locked()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None

            img_path = self.work_dir / f"{stem}.img"
            sve_path = self.work_dir / f"{stem}.sve"
            img_path.write_bytes(data)
            try:
                t0 = time.perf_counter()
                self.proc.stdin.write(f"ENC {img_path.name} {sve_path.name}\n".encode("ascii"))
                self.proc.stdin.flush()
                raw_resp = self.proc.stdout.readline()
                if not raw_resp:
                    self._stop_proc_locked()
                    raise RuntimeError("strata-vision stdout EOF during ENC")
                resp = raw_resp.decode("utf-8", errors="replace").strip()
                if not resp.startswith("OK"):
                    raise RuntimeError(f"strata-vision ENC failed: {resp}")
                parts = resp.split()
                n_tokens = int(parts[1])
                dt_ms = (time.perf_counter() - t0) * 1000.0
                print(f"[vision] encoded {stem} -> {n_tokens} tokens in {dt_ms:.1f} ms", flush=True)
            finally:
                try:
                    img_path.unlink(missing_ok=True)
                except OSError:
                    pass

            self._cache[digest] = (sve_path, n_tokens)
            self._cache.move_to_end(digest)
            while len(self._cache) > MAX_CACHE_ENTRIES:
                _, (old_path, _) = self._cache.popitem(last=False)
                try:
                    old_path.unlink(missing_ok=True)
                except OSError:
                    pass
            return (sve_path, n_tokens)

    def prepare_embeddings(self, sve_paths: list[Path]) -> tuple[Path, bool]:
        """Returns (embeddings_path, is_temp). Single image reuses cached .sve; multi concatenates."""
        if not sve_paths:
            raise ValueError("No embeddings paths provided")
        if len(sve_paths) == 1:
            return (sve_paths[0], False)
        self._ensure_work_dir()
        combined = self.work_dir / f"req-{uuid.uuid4().hex[:12]}.sve"
        with open(combined, "wb") as out_f:
            for p in sve_paths:
                with open(p, "rb") as in_f:
                    out_f.write(in_f.read())
        return (combined, True)

    def stop(self) -> None:
        with self._lock:
            self._stop_proc_locked()
            if self.work_dir.is_dir():
                for pattern in ("req-*.sve", "*.img"):
                    for f in self.work_dir.glob(pattern):
                        try:
                            f.unlink(missing_ok=True)
                        except OSError:
                            pass
        if self.proc is None:
            print("[vision] stopped cleanly.", flush=True)
