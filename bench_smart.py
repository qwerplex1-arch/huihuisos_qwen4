import ast
import json
import os
import re
import statistics
import struct
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from tokenizers import Tokenizer

BASE = Path(r"A:\qwen4-turbo")
ENGINE = r"A:\PolyStrata\strata-poly.exe"
ROCM_BIN = r"A:\PolyStrata\rocm\bin"
MODEL = r"A:\llama-vulkan\models\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
PROF = str(BASE / "profiles" / "qwen4-rx7600.prof")
TOK = Tokenizer.from_file(str(BASE / "tokenizer" / "tokenizer.json"))

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
NORMAL_PRIORITY_CLASS = 0x00000020
ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
HIGH_PRIORITY_CLASS = 0x00000080


def fmt_prompt(user_msg: str, system_msg: str = "") -> list[int]:
    parts = []
    if system_msg:
        parts.append(f"<|im_start|>system\n{system_msg}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n")
    return TOK.encode("".join(parts)).ids


def extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    if m:
        return textwrap.dedent(m[-1]).strip()
    m2 = re.search(r"```(?:python)?\s*\n(.*)", text, flags=re.S)
    if m2:
        return textwrap.dedent(m2.group(1)).strip()
    return textwrap.dedent(text).strip()


def exec_py_test(text: str, test_code: str) -> tuple[bool, str]:
    code = extract_code(text)
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    script = code + "\n\n" + test_code + "\n"
    try:
        p = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=2.5,
            encoding="utf-8",
            errors="replace",
        )
        if p.returncode == 0:
            return True, "ok"
        err = (p.stderr or p.stdout or "").strip().splitlines()
        return False, (err[-1] if err else f"rc={p.returncode}")
    except subprocess.TimeoutExpired:
        return False, "InfiniteLoopTimeout"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def extract_json_obj(text: str):
    m = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    cand = m[0].strip() if m else text.strip()
    # Try direct, else find first { or [
    for s in [cand]:
        try:
            return json.loads(s)
        except Exception:
            pass
    for start_ch, end_ch in [("{", "}"), ("[", "]")]:
        i = cand.find(start_ch)
        j = cand.rfind(end_ch)
        if i != -1 and j > i:
            try:
                return json.loads(cand[i : j + 1])
            except Exception:
                pass
    return None


def check_astar(text: str):
    test = """
grid = [
    [0,0,0,1,0],
    [1,1,0,1,0],
    [0,0,0,0,0],
    [0,1,1,1,0],
    [0,0,0,0,0],
]
path = a_star(grid, (0,0), (4,4))
assert path is not None and path[0] == (0,0) and path[-1] == (4,4), f"bad path {path}"
assert len(path) == 9, f"not shortest: len={len(path)}"
for r, c in path:
    assert grid[r][c] == 0
"""
    return exec_py_test(text, test)


def check_lru(text: str):
    test = """
c = LRUCache(2)
c.put(1, 10)
c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(4, 40)
assert c.get(1) == -1
assert c.get(3) == 30
assert c.get(4) == 40
"""
    return exec_py_test(text, test)


def check_merge(text: str):
    test = """
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[5,7],[1,3],[2,6]]) == [[1,7]]
assert merge_intervals([]) == []
"""
    return exec_py_test(text, test)


def check_brackets(text: str):
    test = """
assert is_valid("({[]})") is True
assert is_valid("([)]") is False
assert is_valid("") is True
assert is_valid("(((") is False
assert is_valid("()[]{}") is True
"""
    return exec_py_test(text, test)


def check_bsearch(text: str):
    test = """
arr = [1, 3, 5, 7, 9, 11]
assert binary_search(arr, 1) == 0
assert binary_search(arr, 7) == 3
assert binary_search(arr, 11) == 5
assert binary_search(arr, 4) == -1
assert binary_search([], 1) == -1
"""
    return exec_py_test(text, test)


def check_tool_json1(text: str):
    obj = extract_json_obj(text)
    if not isinstance(obj, dict):
        return False, "not dict"
    if obj.get("tool") != "run_shell":
        return False, f"wrong tool: {obj.get('tool')}"
    args = obj.get("args")
    if not isinstance(args, dict):
        return False, "missing args dict"
    if "git status" not in str(args.get("cmd", "")):
        return False, f"bad cmd: {args.get('cmd')}"
    if args.get("timeout_sec") != 30:
        return False, f"bad timeout: {args.get('timeout_sec')}"
    return True, "ok"


def check_tool_json2(text: str):
    obj = extract_json_obj(text)
    if not isinstance(obj, list) or len(obj) != 3:
        return False, f"expected list[3], got {type(obj).__name__}"
    for item in obj:
        if not isinstance(item, dict):
            return False, "item not dict"
        if not isinstance(item.get("id"), int):
            return False, "id not int"
        if not isinstance(item.get("name"), str) or not item["name"]:
            return False, "name bad"
        if item.get("priority") not in ("high", "medium", "low"):
            return False, f"bad priority: {item.get('priority')}"
    return True, "ok"


def check_num(expected: str):
    def _fn(text: str):
        nums = re.findall(r"\b\d+\b", text)
        if expected in nums[-4:] or re.search(rf"(?:ответ|итог|осталось|равно|=|пролетит|длина)[^\d]{{0,20}}\b{expected}\b", text, flags=re.I):
            return True, "ok"
        return False, f"expected {expected}, tail={text[-120:]!r}"
    return _fn


def check_ru_quality(text: str):
    if "\ufffd" in text:
        return False, "bad utf8"
    if re.search(r"[\u4e00-\u9fff]", text):
        return False, "CJK leak"
    cyr_words = re.findall(r"[а-яА-ЯёЁ]{3,}", text)
    if len(cyr_words) < 35:
        return False, f"too short ({len(cyr_words)} ru words)"
    return True, "ok"


TASKS = [
    ("py_astar", "py", 550,
     "Напиши функцию `a_star(grid, start, goal)` на Python (4 направления, grid[r][c]==0 свободно, 1 стена), возвращающую список координат (r, c) кратчайшего пути или None. Верни только блок кода Python.",
     check_astar),
    ("py_lru", "py", 450,
     "Implement class `LRUCache(capacity: int)` in Python with O(1) `get(key) -> int` (returns -1 if missing) and `put(key, value) -> None`. Return a clean Python code block.",
     check_lru),
    ("py_merge", "py", 320,
     "Напиши функцию `merge_intervals(intervals)` на Python, которая объединяет перекрывающиеся интервалы [start, end] и возвращает отсортированный список. Только блок кода Python.",
     check_merge),
    ("py_brackets", "py", 280,
     "Write a Python function `is_valid(s: str) -> bool` that checks if brackets `()[]{}` are properly balanced. Return only a Python code block.",
     check_brackets),
    ("py_bsearch", "py", 360,
     "Исправь баг (бесконечный цикл и пропуск элементов) в бинарном поиске и напиши рабочую функцию `binary_search(arr, target) -> int` (индекс или -1). Верни блок кода Python:\n```python\ndef binary_search(arr, target):\n    l, r = 0, len(arr)\n    while l < r:\n        m = (l + r) // 2\n        if arr[m] == target: return m\n        elif arr[m] < target: l = m\n        else: r = m\n    return -1\n```",
     check_bsearch),
    ("tool_json1", "tool", 160,
     'Верни ТОЛЬКО валидный JSON-объект без пояснений: {"tool": "run_shell", "args": {"cmd": "git status", "timeout_sec": 30}}',
     check_tool_json1),
    ("tool_json2", "tool", 240,
     'Return ONLY a valid JSON array of 3 task objects, each with integer "id" (1..3), string "name", and "priority" strictly one of "high", "medium", "low". No extra text.',
     check_tool_json2),
    ("math_apples", "math", 180,
     "У Пети было 5 яблок. 3 он съел, потом ему подарили ещё 2, затем 2 он потерял. Сколько яблок осталось у Пети? Дай краткий расчёт и точный ответ числом.",
     check_num("2")),
    ("math_train", "math", 280,
     "Два поезда выехали навстречу друг другу с расстояния 300 км со скоростями 60 км/ч и 90 км/ч. Одновременно с первым вылетела муха со скоростью 120 км/ч и летает между поездами до их встречи. Сколько километров пролетит муха? Дай расчёт и итоговое число.",
     check_num("240")),
    ("math_arith", "math", 320,
     "Посчитай точно по шагам: 17^2 + 23 * 19 - 144. В конце напиши: Ответ: <число>.",
     check_num("582")),
    ("algo_lis", "math", 320,
     "Найди длину самой длинной строго возрастающей подпоследовательности (LIS) в массиве [10, 9, 2, 5, 3, 7, 101, 18]. Кратко объясни и напиши итоговую длину числом.",
     check_num("4")),
    ("ru_quality", "ru", 240,
     "Объясни простыми словами на русском языке, как работают MoE-модели и спекулятивное декодирование на видеокарте с 8 ГБ видеопамяти.",
     check_ru_quality),
]

TASK_IDS = {name: fmt_prompt(prompt) for name, _, _, prompt, _ in TASKS}


class JitterMonitor:
    def __init__(self):
        self.stop_evt = threading.Event()
        self.samples_ms = []
        self.t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.t.start()

    def _run(self):
        target = 0.010  # 10ms sleep probe
        while not self.stop_evt.is_set():
            t0 = time.perf_counter()
            time.sleep(target)
            over = (time.perf_counter() - t0 - target) * 1000.0
            self.samples_ms.append(max(0.0, over))

    def stop(self):
        self.stop_evt.set()
        self.t.join(timeout=1.0)
        if not self.samples_ms:
            return 0.0, 0
        s = sorted(self.samples_ms)
        p95 = s[int(len(s) * 0.95)]
        freezes = sum(1 for x in s if x > 50.0)
        return round(p95, 2), freezes


def bench_config(
    label: str,
    args: list[str],
    env_extra: dict[str, str],
    priority: int = HIGH_PRIORITY_CLASS,
    use_time_period: bool = True,
) -> dict:
    import ctypes

    if use_time_period:
        ctypes.windll.winmm.timeBeginPeriod(1)

    env = os.environ.copy()
    env["PATH"] = f"{ROCM_BIN};A:\\PolyStrata;" + env.get("PATH", "")
    env["HF_HOME"] = str(BASE / "hf_cache")
    env.update(env_extra)

    cmd = [ENGINE, "--model", MODEL] + args + ["--serve"]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        env=env,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        ctypes.windll.kernel32.SetPriorityClass(int(proc._handle), priority)
    except Exception:
        pass

    stderr_lines = []
    pg_resets = [0]

    def drain():
        for raw in iter(proc.stderr.readline, b""):
            ln = raw.decode("utf-8", errors="replace").rstrip()
            if ln:
                stderr_lines.append(ln)
                if "pressure guard" in ln.lower():
                    pg_resets[0] += 1

    td = threading.Thread(target=drain, daemon=True)
    td.start()

    info = {}
    ready = False
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        raw = proc.stdout.readline()
        if not raw:
            continue
        ln = raw.decode("utf-8", errors="replace").strip()
        if ln.startswith("INFO "):
            for tok in ln[5:].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    info[k] = v
        elif ln.startswith("READY "):
            ready = True
            break
        elif ln.startswith("ERR ") or ln.startswith("FATAL "):
            stderr_lines.append(ln)
            break

    load_s = round(time.perf_counter() - t0, 2)
    if not ready:
        try:
            proc.kill()
        except Exception:
            pass
        if use_time_period:
            ctypes.windll.winmm.timeEndPeriod(1)
        return {
            "label": label,
            "ok": False,
            "error": "\n".join(stderr_lines[-15:]),
        }

    bin_tok = info.get("bin_tok") == "1"
    vram_slots = int(info.get("expert_slots", 0) or 0)

    # 1 warm-up turn (not scored)
    def run_gen(ids: list[int], max_new: int, req_timeout: float = 35.0):
        res_box = [None]
        err_box = [None]

        def _do():
            try:
                if bin_tok and len(ids) >= 64:
                    hdr = f"GEN {max_new} bin={len(ids)}\n".encode("ascii")
                    proc.stdin.write(hdr + struct.pack(f"<{len(ids)}i", *ids))
                else:
                    proc.stdin.write(f"GEN {max_new} {','.join(str(x) for x in ids)}\n".encode("ascii"))
                proc.stdin.flush()
                out_ids = []
                done_line = None
                while True:
                    raw = proc.stdout.readline()
                    if not raw:
                        raise RuntimeError("EOF during GEN")
                    ln = raw.decode("utf-8", errors="replace").strip()
                    if ln.startswith("T "):
                        out_ids.append(int(ln[2:]))
                    elif ln.startswith("DONE "):
                        done_line = ln
                        break
                    elif ln.startswith("ERR ") or ln.startswith("FATAL "):
                        raise RuntimeError(ln)
                f = done_line.split()
                gen = int(f[1])
                ptok = int(f[2])
                p_ms = float(f[3])
                d_ms = float(f[4])
                acc = int(f[6]) if len(f) >= 9 else 0
                off = int(f[7]) if len(f) >= 9 else 0
                hits = int(f[9]) if len(f) >= 11 else 0
                lookups = int(f[10]) if len(f) >= 11 else 0
                text = TOK.decode(out_ids, skip_special_tokens=True)
                res_box[0] = {
                    "text": text,
                    "gen": gen,
                    "tps": (gen / (d_ms / 1000.0)) if d_ms > 0 else 0.0,
                    "pp_tps": (ptok / (p_ms / 1000.0)) if p_ms > 0 else 0.0,
                    "hit_pct": (100.0 * hits / lookups) if lookups > 0 else 0.0,
                    "acc": acc,
                    "off": off,
                    "acc_pct": (100.0 * acc / off) if off > 0 else 0.0,
                }
            except Exception as exc:
                err_box[0] = exc

        wt = threading.Thread(target=_do, daemon=True)
        wt.start()
        wt.join(timeout=req_timeout)
        if wt.is_alive():
            try:
                proc.kill()
            except Exception:
                pass
            raise TimeoutError(f"GEN timed out after {req_timeout}s")
        if err_box[0] is not None:
            raise err_box[0]
        return res_box[0]

    try:
        # Short warm-up
        run_gen(fmt_prompt("Скажи привет."), 32)

        jm = JitterMonitor()
        jm.start()

        task_results = []
        for name, cat, max_new, _, checker in TASKS:
            r = run_gen(TASK_IDS[name], max_new)
            passed, reason = checker(r["text"])
            task_results.append({
                "name": name,
                "cat": cat,
                "passed": passed,
                "reason": reason,
                "tps": round(r["tps"], 2),
                "pp_tps": round(r["pp_tps"], 1),
                "hit_pct": round(r["hit_pct"], 1),
                "acc_pct": round(r["acc_pct"], 1),
                "gen": r["gen"],
                "acc": r["acc"],
                "off": r["off"],
            })

        jit_p95, freezes = jm.stop()
    except Exception as exc:
        try:
            proc.kill()
        except Exception:
            pass
        if use_time_period:
            ctypes.windll.winmm.timeEndPeriod(1)
        return {
            "label": label,
            "ok": False,
            "error": f"{exc}\n" + "\n".join(stderr_lines[-12:]),
        }

    try:
        proc.stdin.write(b"QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=8)
    except Exception:
        proc.kill()

    if use_time_period:
        ctypes.windll.winmm.timeEndPeriod(1)

    tps_list = [x["tps"] for x in task_results]
    tot_acc = sum(x["acc"] for x in task_results)
    tot_off = sum(x["off"] for x in task_results)
    passed_cnt = sum(1 for x in task_results if x["passed"])
    py_pass = sum(1 for x in task_results if x["cat"] == "py" and x["passed"])
    tool_pass = sum(1 for x in task_results if x["cat"] == "tool" and x["passed"])
    math_pass = sum(1 for x in task_results if x["cat"] == "math" and x["passed"])
    ru_pass = sum(1 for x in task_results if x["cat"] == "ru" and x["passed"])

    # Capture any notable drafter/loaded lines from stderr
    notes = [
        l for l in stderr_lines
        if any(k in l.lower() for k in ("dflash", "dmtp", "draft", "loaded in", "vocab", "pressure"))
    ][:12]

    return {
        "label": label,
        "ok": True,
        "load_s": load_s,
        "slots": vram_slots,
        "score": f"{passed_cnt}/{len(TASKS)}",
        "score_pct": round(100.0 * passed_cnt / len(TASKS), 1),
        "py": f"{py_pass}/5",
        "tool": f"{tool_pass}/2",
        "math": f"{math_pass}/4",
        "ru": f"{ru_pass}/1",
        "avg_tps": round(statistics.mean(tps_list), 2),
        "med_tps": round(statistics.median(tps_list), 2),
        "peak_tps": round(max(tps_list), 2),
        "avg_pp": round(statistics.mean(x["pp_tps"] for x in task_results), 1),
        "avg_hit": round(statistics.mean(x["hit_pct"] for x in task_results), 1),
        "draft_acc": round(100.0 * tot_acc / tot_off, 1) if tot_off else 0.0,
        "jit_p95_ms": jit_p95,
        "freezes": freezes,
        "pg_resets": pg_resets[0],
        "failed_tasks": [f"{x['name']}({x['reason']})" for x in task_results if not x["passed"]],
        "notes": notes,
        "tasks": task_results,
    }


if __name__ == "__main__":
    print("bench_smart module ready. Tasks:", len(TASKS))
