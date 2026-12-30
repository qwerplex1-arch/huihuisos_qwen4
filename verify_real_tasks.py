import ast
import json
import re
import sys
import time
import requests

URL = "http://127.0.0.1:8080"


def wait_health(timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(f"{URL}/health", timeout=3)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError("Server health check timed out")


def stream_chat(label: str, messages: list[dict], max_tokens: int = 280, temperature: float = 0.0) -> tuple[str, dict]:
    t0 = time.perf_counter()
    first_t = None
    content = []
    reasoning = []
    stats = {}

    with requests.post(
        f"{URL}/v1/chat/completions",
        json={
            "model": "Qwen4-35B-A3B",
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "enable_thinking": False,
        },
        stream=True,
        timeout=120,
    ) as r:
        r.raise_for_status()
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data: "):
                continue
            payload = raw[6:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            choices = obj.get("choices") or []
            if choices:
                d = choices[0].get("delta") or {}
                if d.get("reasoning_content"):
                    if first_t is None:
                        first_t = time.perf_counter()
                    reasoning.append(d["reasoning_content"])
                if d.get("content"):
                    if first_t is None:
                        first_t = time.perf_counter()
                    content.append(d["content"])
            if obj.get("qwen4_turbo"):
                stats = obj["qwen4_turbo"]

    wall_s = time.perf_counter() - t0
    full_text = "".join(content)
    bad_utf8 = "\ufffd" in full_text
    print(f"\n=== [{label}] ===")
    print(
        f"  preset={stats.get('preset')} | gen={stats.get('generated')} tok | "
        f"GEN={stats.get('gen_tok_s', 0):.2f} t/s | PP={stats.get('prompt_tok_s', 0):.1f} t/s | "
        f"TTFT={stats.get('ttft_ms', 0):.0f} ms | wall={wall_s:.2f}s | "
        f"VRAM_HIT={stats.get('vram_hit_pct', 0):.1f}% | "
        f"SPEC_ACC={stats.get('drafts_accepted', 0)}/{stats.get('drafts_offered', 0)} ({stats.get('draft_accept_pct', 0):.1f}%) | "
        f"REUSED={stats.get('reused', 0)} | bad_utf8={bad_utf8}"
    )
    print(f"  preview: {full_text[:280].replace(chr(10), ' ')}")
    return full_text, stats


def check_py_block(text: str) -> str:
    blocks = re.findall(r"```python\s*(.*?)```", text, flags=re.S)
    if not blocks:
        return "NO_CODE_BLOCK"
    try:
        ast.parse(blocks[0])
        return "VALID_AST"
    except SyntaxError as e:
        return f"SYNTAX_ERR: {e}"


def switch_preset(name: str):
    r = requests.post(f"{URL}/api/preset", json={"preset": name}, timeout=120)
    r.raise_for_status()
    return r.json()


def check_endpoints():
    for ep in ("/", "/v1/models", "/props", "/api/stats"):
        r = requests.get(f"{URL}{ep}", timeout=5)
        assert r.status_code == 200, f"{ep} returned {r.status_code}"
        print(f"  GET {ep:12s} -> {r.status_code} ({len(r.content)} bytes)")


def main():
    h = wait_health()
    print("Health:", h)
    check_endpoints()

    task1_msgs = [
        {"role": "user", "content": "Напиши быструю реализацию алгоритма A* на Python для сетки с препятствиями и кратко объясни, как ускорить эвристику."}
    ]
    t1_text, t1_stats = stream_chat("TURBO - Task 1 (RU Python A*)", task1_msgs, max_tokens=640)
    print("  Python AST:", check_py_block(t1_text))

    task2_msgs = [
        {"role": "user", "content": "Объясни простыми словами, как работает Mixture-of-Experts (MoE) вместе со спекулятивным декодированием на видеокарте с 8 ГБ VRAM."}
    ]
    t2_text, t2_stats = stream_chat("TURBO - Task 2 (RU MoE explanation)", task2_msgs, max_tokens=280)

    # Multi-turn follow-up on Task 1 (tests KV prefix cache RESUME > 0)
    task3_msgs = task1_msgs + [
        {"role": "assistant", "content": t1_text},
        {"role": "user", "content": "Теперь добавь в функцию поддержку диагональных переходов (8 направлений) с ценой sqrt(2)."},
    ]
    t3_text, t3_stats = stream_chat("TURBO - Task 3 (Multi-turn KV reuse)", task3_msgs, max_tokens=560)
    print("  Python AST:", check_py_block(t3_text))

    # Switch to lossless and benchmark Task 1
    if "--skip-lossless" not in sys.argv:
        print("\nSwitching to LOSSLESS preset...")
        sw = switch_preset("lossless")
        print("Switched:", sw.get("active_preset"), "slots=", sw.get("expert_slots"))
        tl_text, tl_stats = stream_chat("LOSSLESS - Task 1 (RU Python A*)", task1_msgs, max_tokens=640)
        print("  Python AST:", check_py_block(tl_text))
        # Switch back to turbo
        switch_preset("turbo")


if __name__ == "__main__":
    main()
