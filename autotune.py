import ast
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer

BASE = Path(r"A:\qwen4-turbo")
ENGINE = r"A:\PolyStrata\strata-poly.exe"
ROCM_BIN = r"A:\PolyStrata\rocm\bin"
MODEL = r"A:\llama-vulkan\models\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
PROF = str(BASE / "profiles" / "qwen4-rx7600.prof")
DMTP_DIR = str(BASE / "drafters" / "dmtp")
DFLASH2_DIR = str(BASE / "drafters" / "dflash2")
LUT_NATIVE = str(BASE / "cache" / "cold_lut.bin")
LUT_Q2 = str(BASE / "cache" / "cold_q2_lut.bin")

TOK = Tokenizer.from_file(str(BASE / "tokenizer" / "tokenizer.json"))

PROMPTS = {
    "ru_astar": (
        "<|im_start|>user\n"
        "Напиши быструю реализацию алгоритма A* на Python для сетки с препятствиями "
        "и кратко объясни, как ускорить эвристику.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    ),
    "ru_arch": (
        "<|im_start|>user\n"
        "Объясни простыми словами, как работает Mixture-of-Experts (MoE) вместе со "
        "спекулятивным декодированием на видеокарте с 8 ГБ VRAM.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    ),
    "en_json": (
        "<|im_start|>user\n"
        "Write a clean Python dataclass parser that validates a JSON config for a web server "
        "(host, port, workers, tls_enabled, timeout_sec) and raises clear ValueErrors.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    ),
}

PROMPT_IDS = {k: TOK.encode(v).ids for k, v in PROMPTS.items()}

BASE_ENV = {
    "STRATA_WDDM_OTHERS": "0",
    "STRATA_WDDM_MARGIN_MIB": "384",
    "STRATA_POLY_BELL": "0",
    "DEBUG_HIP_DYNAMIC_QUEUES": "0",
    "STRATA_POLY_CPU_SPIN_US": "200",
    "HF_HOME": str(BASE / "hf_cache"),
}


def check_python_syntax(text: str):
    blocks = re.findall(r"```python\s*(.*?)```", text, flags=re.S)
    if not blocks:
        return None
    try:
        ast.parse(blocks[0])
        return True
    except SyntaxError:
        return False


def has_cyrillic(text: str) -> bool:
    return bool(re.search(r"[а-яА-ЯёЁ]", text))


def run_one(name: str, args: list[str], env_extra: dict | None = None,
            prompt_key: str = "ru_astar", max_new: int = 256, timeout: int = 120,
            use_profile: bool = True) -> dict:
    env = os.environ.copy()
    env["PATH"] = f"{ROCM_BIN};A:\\PolyStrata;" + env.get("PATH", "")
    env.update(BASE_ENV)
    if env_extra:
        env.update(env_extra)

    tok_ids = PROMPT_IDS[prompt_key]
    cmd = [
        ENGINE, "--model", MODEL, "--kv", "q4_0", "--ram-experts-mib", "-1",
    ]
    if use_profile:
        cmd += ["--expert-profile", PROF]
    cmd += args + ["--tokens", ",".join(str(t) for t in tok_ids), "--max-new", str(max_new)]

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"name": name, "prompt": prompt_key, "ok": False, "error": "timeout"}

    wall = time.perf_counter() - t0
    stderr = proc.stderr or ""
    stdout = proc.stdout or ""

    res = {
        "name": name,
        "prompt": prompt_key,
        "rc": proc.returncode,
        "wall_s": round(wall, 1),
        "ok": proc.returncode == 0,
    }

    m = re.search(
        r"prompt\s+(\d+)\s+tokens\s+([\d.]+)\s+tok/s,\s+generated\s+(\d+)\s+tokens\s+([\d.]+)\s+tok/s.*?"
        r"experts from VRAM\s+([\d.]+)%.*?CPU experts\s+([\d.]+)\s+ms/token.*?"
        r"router wait\s+([\d.]+)\s+ms/token.*?(\d+)\s+of\s+(\d+)\s+guessed tokens right",
        stderr,
    )
    if m:
        res.update({
            "prompt_toks": int(m.group(1)),
            "prompt_tps": float(m.group(2)),
            "gen_toks": int(m.group(3)),
            "gen_tps": float(m.group(4)),
            "vram_hit_pct": float(m.group(5)),
            "cpu_ms": float(m.group(6)),
            "router_ms": float(m.group(7)),
            "draft_acc": int(m.group(8)),
            "draft_tot": int(m.group(9)),
            "draft_pct": round(100.0 * int(m.group(8)) / max(1, int(m.group(9))), 1),
        })
    else:
        res["ok"] = False
        res["error"] = "no_stats"
        res["tail"] = "\n".join(stderr.splitlines()[-10:])

    ml = re.search(r"loaded in\s+([\d.]+)\s+s;\s+(\d+)\s+of\s+(\d+).*?\(([\d.]+)\s+GiB\)", stderr)
    if ml:
        res["load_s"] = float(ml.group(1))
        res["vram_slots"] = int(ml.group(2))
        res["vram_gib"] = float(ml.group(4))
    res["pressure_events"] = len(re.findall(r"VRAM pressure guard", stderr))

    # Decode generated token IDs from last line of stdout
    gen_ids = []
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line and re.fullmatch(r"\d+(,\d+)*", line):
            gen_ids = [int(x) for x in line.split(",")]
            break
    if gen_ids:
        text = TOK.decode(gen_ids, skip_special_tokens=False)
        res["sample"] = text[:260].replace("\n", "\\n")
        res["has_cyr"] = has_cyrillic(text)
        res["py_ok"] = check_python_syntax(text)
    else:
        res["sample"] = ""
    return res


def fmt(r: dict) -> str:
    if not r.get("ok"):
        return f"FAIL {r['name']:36s} [{r['prompt']}] rc={r.get('rc')} err={r.get('error')} {r.get('tail','')[:160]}"
    return (
        f"OK   {r['name']:36s} [{r['prompt']:8s}] "
        f"GEN={r['gen_tps']:6.2f} t/s | PP={r['prompt_tps']:5.1f} | "
        f"VRAM={r['vram_hit_pct']:4.1f}% ({r.get('vram_slots',0)} slots, pguard={r['pressure_events']}) | "
        f"CPU={r['cpu_ms']:4.1f}ms | RWAIT={r['router_ms']:4.1f}ms | "
        f"ACC={r['draft_acc']}/{r['draft_tot']} ({r['draft_pct']:4.1f}%) | "
        f"cyr={r.get('has_cyr')} py={r.get('py_ok')}"
    )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    results = []

    if mode in ("all", "sweep1"):
        print("=== SWEEP 1: BASELINE / DRAFTERS / VRAM / GRAPHS / THREADS ===")
        configs = [
            ("base_nographs_sw16_t12_v5900", ["--no-graphs", "--max-vram-mib", "5900", "--expert-swaps", "16", "--threads", "12"], {}),
            ("mtp_q4head_nographs_sw16", ["--no-graphs", "--max-vram-mib", "5900", "--expert-swaps", "16", "--threads", "12", "--draft-head-q4"], {}),
            ("mtp_screen_nographs_sw16", ["--no-graphs", "--max-vram-mib", "5900", "--expert-swaps", "16", "--threads", "12", "--draft-screen"], {}),
            ("base_nographs_sw16_t12_v6100", ["--no-graphs", "--max-vram-mib", "6100", "--expert-swaps", "16", "--threads", "12"], {}),
            ("base_nographs_sw16_t12_v6250", ["--no-graphs", "--max-vram-mib", "6250", "--expert-swaps", "16", "--threads", "12"], {}),
            ("base_nographs_sw16_t14_v5900", ["--no-graphs", "--max-vram-mib", "5900", "--expert-swaps", "16", "--threads", "14"], {}),
            ("base_nographs_sw16_t16_v5900", ["--no-graphs", "--max-vram-mib", "5900", "--expert-swaps", "16", "--threads", "16"], {}),
            ("base_nographs_sw32_t12_spin500", ["--no-graphs", "--max-vram-mib", "5900", "--expert-swaps", "32", "--threads", "12"], {"STRATA_POLY_CPU_SPIN_US": "500"}),
            ("base_graphs_sw0_t12_v5900", ["--max-vram-mib", "5900", "--expert-swaps", "0", "--threads", "12"], {}),
            ("base_graphs_sw0_t14_v6100", ["--max-vram-mib", "6100", "--expert-swaps", "0", "--threads", "14"], {}),
            ("base_graphs_sw0_stepg_t12", ["--max-vram-mib", "5900", "--expert-swaps", "0", "--threads", "12"], {"STRATA_POLY_STEP_GRAPHS": "1"}),
            ("base_graphs_sw0_passg_t12", ["--max-vram-mib", "5900", "--expert-swaps", "0", "--threads", "12"], {"STRATA_POLY_PASS_GRAPHS": "1"}),
        ]
        # Add DMTP with draft-head-q4 / draft-screen / capped l4 window
        if (Path(DMTP_DIR) / "model.safetensors").exists() and (Path(DMTP_DIR) / "model.safetensors").stat().st_size > 500_000_000:
            configs.append(("dmtp_q8_cap2048_v5900", ["--no-graphs", "--max-vram-mib", "5900", "--expert-swaps", "16", "--threads", "12", "--dmtp", DMTP_DIR, "--dmtp-weights", "q8", "--dmtp-full-window", "2048", "--draft-head-q4"], {}))
            configs.append(("dmtp_q8_cap2048_graphs_sw0", ["--max-vram-mib", "5900", "--expert-swaps", "0", "--threads", "12", "--dmtp", DMTP_DIR, "--dmtp-weights", "q8", "--dmtp-full-window", "2048", "--draft-head-q4"], {}))
        # Add DFlash2 if downloaded (>700MB)
        if (Path(DFLASH2_DIR) / "model.safetensors").exists() and (Path(DFLASH2_DIR) / "model.safetensors").stat().st_size > 700_000_000:
            configs.append(("dflash2_nographs_sw16_v5900", ["--no-graphs", "--max-vram-mib", "5900", "--expert-swaps", "16", "--threads", "12", "--dflash2", DFLASH2_DIR, "--draft-head-q4"], {}))
            configs.append(("dflash2_graphs_sw0_v5900", ["--max-vram-mib", "5900", "--expert-swaps", "0", "--threads", "12", "--dflash2", DFLASH2_DIR, "--draft-head-q4"], {}))

        for name, args, env_ex in configs:
            r = run_one(name, args, env_ex)
            results.append(r)
            print(fmt(r), flush=True)

    if mode in ("all", "sweep2"):
        print("\n=== SWEEP 2: HIP RDNA3 FLAGS / COLD LUT / CACHE-BIAS-FROM-RANK ===")
        hip_flags = [
            ("hip_fused_qkv", {"STRATA_POLY_HIP_FUSED_QKV": "1"}),
            ("hip_shexp_overlap", {"STRATA_POLY_HIP_SHEXP_OVERLAP": "1"}),
            ("hip_gdn_z_overlap", {"STRATA_POLY_HIP_GDN_Z_OVERLAP": "1"}),
            ("hip_qsa_fast", {"STRATA_QSA_HIP_FAST": "1"}),
            ("hip_fast_dec", {"STRATA_HIP_FAST_DEC": "1"}),
            ("hip_res16", {"STRATA_POLY_HIP_RES16": "1"}),
            ("hip_grouped", {"STRATA_POLY_HIP_GROUPED": "1"}),
            ("hip_exp8", {"STRATA_HIP_EXP8": "1"}),
            ("hip_all_safe", {
                "STRATA_POLY_HIP_FUSED_QKV": "1",
                "STRATA_POLY_HIP_SHEXP_OVERLAP": "1",
                "STRATA_POLY_HIP_GDN_Z_OVERLAP": "1",
                "STRATA_QSA_HIP_FAST": "1",
                "STRATA_HIP_FAST_DEC": "1",
            }),
        ]
        base = ["--no-graphs", "--max-vram-mib", "5900", "--expert-swaps", "16", "--threads", "12"]
        for name, env_ex in hip_flags:
            r = run_one(name, base, env_ex)
            results.append(r)
            print(fmt(r), flush=True)

        # Cache-aware tail routing tests
        cb_configs = [
            ("cb_rank2_bias0.8", base + ["--cache-bias-from-rank", "2", "--cache-bias", "0.8"]),
            ("cb_rank2_bias1.2", base + ["--cache-bias-from-rank", "2", "--cache-bias", "1.2"]),
            ("cb_rank2_bias1.6", base + ["--cache-bias-from-rank", "2", "--cache-bias", "1.6"]),
            ("cb_rank2_b1.2_skip0.03", base + ["--cache-bias-from-rank", "2", "--cache-bias", "1.2", "--skip-weight", "0.03", "--tail-renorm"]),
            ("cb_rank2_b1.2_skip0.05", base + ["--cache-bias-from-rank", "2", "--cache-bias", "1.2", "--skip-weight", "0.05", "--tail-renorm"]),
            ("cold_lut_native", base + ["--cold-lut", "--cold-lut-cache", LUT_NATIVE], ),
            ("cold_q2_lut_cached", base + ["--cold-q2-lut", "--cold-lut-cache", LUT_Q2]),
        ]
        for name, args in cb_configs:
            r = run_one(name, args, {}, timeout=180)
            results.append(r)
            print(fmt(r), flush=True)

    out_path = BASE / f"autotune_{mode}.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {len(results)} results to {out_path}")


if __name__ == "__main__":
    main()
