import asyncio
import atexit
import json
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Keep any accidental HF cache strictly on A:
os.environ.setdefault("HF_HOME", r"A:\qwen4-turbo\hf_cache")

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import uvicorn

sys.path.insert(0, str(Path(__file__).parent))
from engine_core import GenStats, StrataServeEngine
from tokenizer_wrap import (
    Qwen4Tokenizer,
    StopStringFilter,
    StreamingDetokenizer,
    ThinkStreamSplitter,
)
from vision_encoder import StrataVisionEncoder

MODEL_ID = "Qwen4-35B-A3B"
STATIC_INDEX = Path(__file__).parent / "static" / "index.html"

tok = Qwen4Tokenizer()
engine = StrataServeEngine()
vision = StrataVisionEncoder(cfg=engine.cfg)


@asynccontextmanager
async def lifespan(app: FastAPI):
    preset = os.environ.get("QWEN4_TURBO_PRESET")
    await asyncio.get_running_loop().run_in_executor(None, engine.start, preset)
    try:
        yield
    finally:
        vision.stop()
        engine.stop()


atexit.register(vision.stop)
atexit.register(engine.stop)

app = FastAPI(title="Qwen4 Turbo Engine (RX 7600)", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _normalize_stop(stop: Any) -> list[str]:
    if not stop:
        return []
    if isinstance(stop, str):
        return [stop]
    if isinstance(stop, list):
        return [s for s in stop if isinstance(s, str) and s]
    return []


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


@app.get("/")
async def index():
    if STATIC_INDEX.exists():
        return FileResponse(STATIC_INDEX)
    return JSONResponse({"status": "ok", "engine": "qwen4-turbo-rx7600"})


@app.get("/health")
async def health():
    if engine.is_running and engine.ready:
        return {
            "status": "ok",
            "preset": engine.preset_name,
            "expert_slots": engine._vram_slots,
            "vision_available": vision.available,
            "vision_running": vision.is_running,
        }
    return JSONResponse({"status": "loading"}, status_code=503)


@app.get("/props")
async def props():
    return {
        "modalities": {"vision": vision.available},
        "engine": "qwen4-turbo-rx7600",
        "model": MODEL_ID,
        "preset": engine.preset_name,
        "context": int(engine.info.get("context", 8192) or 8192),
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "qwen4-turbo-local",
            }
        ],
    }


@app.get("/api/stats")
async def api_stats():
    data = engine.get_stats()
    data["vision_available"] = vision.available
    data["vision_running"] = vision.is_running
    return data


@app.post("/api/preset")
async def api_preset(req: Request):
    body = await req.json()
    preset = str(body.get("preset", "")).strip()
    if preset not in engine.cfg.get("presets", {}):
        raise HTTPException(status_code=400, detail=f"Unknown preset: {preset}")
    if preset == engine.preset_name and engine.is_running:
        return engine.get_stats()
    try:
        stats = await engine.switch_preset(preset)
        return stats
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    body = await req.json()
    messages = body.get("messages") or []
    stream = bool(body.get("stream", False))
    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
    temperature = body.get("temperature")
    top_p = body.get("top_p")
    top_k = body.get("top_k")
    min_p = body.get("min_p")
    rep_pen = body.get("repetition_penalty", body.get("repeat_penalty"))
    freq_pen = body.get("frequency_penalty")
    pres_pen = body.get("presence_penalty")
    pen_last_n = body.get("penalty_last_n", body.get("repeat_last_n"))
    seed = body.get("seed")
    stops = _normalize_stop(body.get("stop"))
    enable_thinking = bool(body.get("enable_thinking", False))

    prompt, image_sources = tok.build_prompt_and_images(messages, enable_thinking=enable_thinking)
    prompt_ids = tok.encode(prompt)
    emb_path: Path | None = None
    emb_is_temp = False
    image_pad: int | None = None

    if image_sources:
        if not vision.available:
            raise HTTPException(
                status_code=400,
                detail="Vision encoder is not available (missing strata-vision.exe, mmproj, or model).",
            )
        sve_paths: list[Path] = []
        token_counts: list[int] = []
        try:
            for src in image_sources:
                p, n_tok = await asyncio.to_thread(vision.encode_image, src)
                sve_paths.append(p)
                token_counts.append(n_tok)
            prompt_ids = tok.expand_image_pads(prompt_ids, token_counts)
            emb_path, emb_is_temp = vision.prepare_embeddings(sve_paths)
            image_pad = tok.image_pad_id
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Image encoding failed: {exc}")

    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    emb_path_str = str(emb_path) if emb_path is not None else None

    def _cleanup_temp_emb() -> None:
        if emb_is_temp and emb_path is not None:
            try:
                emb_path.unlink(missing_ok=True)
            except OSError:
                pass

    if stream:
        async def event_gen():
            detok = StreamingDetokenizer(tok)
            splitter = ThinkStreamSplitter(start_in_thinking=enable_thinking)
            stop_flt = StopStringFilter(stops)
            sent_role = False
            stats: GenStats | None = None
            hit_stop = False

            try:
                async for kind, val in engine.stream_generate(
                    prompt_ids=prompt_ids,
                    max_new=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    repetition_penalty=rep_pen,
                    frequency_penalty=freq_pen,
                    presence_penalty=pres_pen,
                    penalty_last_n=pen_last_n,
                    seed=seed,
                    embeddings_path=emb_path_str,
                    image_pad=image_pad,
                ):
                    if kind == "token":
                        if hit_stop:
                            continue
                        tid = int(val)  # type: ignore[arg-type]
                        if tid in tok.stop_ids:
                            hit_stop = True
                            continue
                        delta = detok.push(tid)
                        if not delta:
                            continue
                        filtered = stop_flt.push(delta)
                        if filtered:
                            for sk, stxt in splitter.push(filtered):
                                d: dict[str, Any] = {}
                                if not sent_role:
                                    d["role"] = "assistant"
                                    sent_role = True
                                if sk == "reasoning":
                                    d["reasoning_content"] = stxt
                                else:
                                    d["content"] = stxt
                                yield _sse({
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": MODEL_ID,
                                    "choices": [{"index": 0, "delta": d, "finish_reason": None}],
                                })
                        if stop_flt.triggered:
                            hit_stop = True
                    elif kind == "done":
                        stats = val  # type: ignore[assignment]

                # Flush pending buffers
                tail = detok.flush() + stop_flt.flush()
                if tail and not stop_flt.triggered:
                    for sk, stxt in splitter.push(tail):
                        d = {"reasoning_content": stxt} if sk == "reasoning" else {"content": stxt}
                        yield _sse({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": d, "finish_reason": None}],
                        })
                for sk, stxt in splitter.flush():
                    d = {"reasoning_content": stxt} if sk == "reasoning" else {"content": stxt}
                    yield _sse({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": d, "finish_reason": None}],
                    })

                finish_reason = "stop"
                if stats and stats.finish == "length":
                    finish_reason = "length"
                final_chunk: dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
                if stats:
                    final_chunk["usage"] = {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated,
                        "total_tokens": stats.prompt_tokens + stats.generated,
                    }
                    final_chunk["qwen4_turbo"] = stats.to_dict()
                yield _sse(final_chunk)
                yield "data: [DONE]\n\n"
            except Exception as exc:
                yield _sse({"error": {"message": str(exc), "type": "engine_error"}})
                yield "data: [DONE]\n\n"
            finally:
                _cleanup_temp_emb()

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    # Non-streaming response
    out_ids: list[int] = []
    stats: GenStats | None = None
    try:
        async for kind, val in engine.stream_generate(
            prompt_ids=prompt_ids,
            max_new=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=rep_pen,
            frequency_penalty=freq_pen,
            presence_penalty=pres_pen,
            penalty_last_n=pen_last_n,
            seed=seed,
            embeddings_path=emb_path_str,
            image_pad=image_pad,
        ):
            if kind == "token":
                tid = int(val)  # type: ignore[arg-type]
                if tid in tok.stop_ids:
                    continue
                out_ids.append(tid)
            elif kind == "done":
                stats = val  # type: ignore[assignment]
    finally:
        _cleanup_temp_emb()

    full_text = tok.decode(out_ids, skip_special_tokens=True)
    for s in stops:
        idx = full_text.find(s)
        if idx != -1:
            full_text = full_text[:idx]

    reasoning = ""
    content = full_text
    if enable_thinking:
        if "</think>" in full_text:
            r, c = full_text.split("</think>", 1)
            reasoning = r.replace("<think>", "").strip()
            content = c.strip()
        else:
            reasoning = full_text.strip()
            content = ""
    elif "<think>" in full_text and "</think>" in full_text:
        r, c = full_text.split("</think>", 1)
        reasoning = r.replace("<think>", "").strip()
        content = c.strip()

    msg_obj: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg_obj["reasoning_content"] = reasoning

    finish_reason = "length" if (stats and stats.finish == "length") else "stop"
    return {
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_ID,
        "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": stats.prompt_tokens if stats else len(prompt_ids),
            "completion_tokens": stats.generated if stats else len(out_ids),
            "total_tokens": (stats.prompt_tokens + stats.generated) if stats else (len(prompt_ids) + len(out_ids)),
        },
        "qwen4_turbo": stats.to_dict() if stats else None,
    }


@app.post("/v1/completions")
async def completions(req: Request):
    body = await req.json()
    prompt = body.get("prompt", "")
    if isinstance(prompt, list):
        prompt = prompt[0] if prompt else ""
    max_tokens = int(body.get("max_tokens") or 256)
    stream = bool(body.get("stream", False))
    stops = _normalize_stop(body.get("stop"))
    prompt_ids = tok.encode(str(prompt))
    req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if stream:
        async def gen():
            detok = StreamingDetokenizer(tok)
            stop_flt = StopStringFilter(stops)
            stats: GenStats | None = None
            hit_stop = False
            async for kind, val in engine.stream_generate(
                prompt_ids=prompt_ids,
                max_new=max_tokens,
                temperature=body.get("temperature"),
                top_p=body.get("top_p"),
                top_k=body.get("top_k"),
                min_p=body.get("min_p"),
                seed=body.get("seed"),
            ):
                if kind == "token":
                    if hit_stop:
                        continue
                    tid = int(val)  # type: ignore[arg-type]
                    if tid in tok.stop_ids:
                        hit_stop = True
                        continue
                    txt = stop_flt.push(detok.push(tid))
                    if txt:
                        yield _sse({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [{"text": txt, "index": 0, "finish_reason": None}],
                        })
                    if stop_flt.triggered:
                        hit_stop = True
                elif kind == "done":
                    stats = val  # type: ignore[assignment]
            tail = detok.flush() + stop_flt.flush()
            if tail and not stop_flt.triggered:
                yield _sse({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"text": tail, "index": 0, "finish_reason": None}],
                })
            yield _sse({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": MODEL_ID,
                "choices": [{"text": "", "index": 0, "finish_reason": "length" if (stats and stats.finish == "length") else "stop"}],
                "qwen4_turbo": stats.to_dict() if stats else None,
            })
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    out_ids: list[int] = []
    stats: GenStats | None = None
    async for kind, val in engine.stream_generate(
        prompt_ids=prompt_ids,
        max_new=max_tokens,
        temperature=body.get("temperature"),
        top_p=body.get("top_p"),
        top_k=body.get("top_k"),
        min_p=body.get("min_p"),
        seed=body.get("seed"),
    ):
        if kind == "token":
            tid = int(val)  # type: ignore[arg-type]
            if tid not in tok.stop_ids:
                out_ids.append(tid)
        elif kind == "done":
            stats = val  # type: ignore[assignment]

    text = tok.decode(out_ids, skip_special_tokens=True)
    for s in stops:
        i = text.find(s)
        if i != -1:
            text = text[:i]
    return {
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": MODEL_ID,
        "choices": [{"text": text, "index": 0, "finish_reason": "length" if (stats and stats.finish == "length") else "stop"}],
        "usage": {
            "prompt_tokens": stats.prompt_tokens if stats else len(prompt_ids),
            "completion_tokens": stats.generated if stats else len(out_ids),
            "total_tokens": (stats.prompt_tokens + stats.generated) if stats else (len(prompt_ids) + len(out_ids)),
        },
        "qwen4_turbo": stats.to_dict() if stats else None,
    }


if __name__ == "__main__":
    host = os.environ.get("QWEN4_HOST", "127.0.0.1")
    port = int(os.environ.get("QWEN4_PORT", "8080"))
    print(f"[server] Qwen4 Turbo Studio: http://{host}:{port}", flush=True)
    print(f"[server] OpenAI API:         http://{host}:{port}/v1", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
