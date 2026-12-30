import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import autotune as at

BASE_ARGS = ["--max-vram-mib", "5900", "--expert-swaps", "0", "--threads", "12"]
BASE_NOGRAPH = ["--no-graphs", "--max-vram-mib", "6100", "--expert-swaps", "16", "--threads", "12"]


def main():
    results = []
    configs = [
        # Winner baseline + draft-head-q4 + VRAM ceiling sweep
        ("g_v5900_base", BASE_ARGS, {}),
        ("g_v5900_q4head", BASE_ARGS + ["--draft-head-q4"], {}),
        ("g_v6050_q4head", ["--max-vram-mib", "6050", "--expert-swaps", "0", "--threads", "12", "--draft-head-q4"], {}),
        ("g_v6150_q4head", ["--max-vram-mib", "6150", "--expert-swaps", "0", "--threads", "12", "--draft-head-q4"], {}),
        ("g_v5900_t10_q4head", ["--max-vram-mib", "5900", "--expert-swaps", "0", "--threads", "10", "--draft-head-q4"], {}),
        ("g_v5900_q4head_spin500", BASE_ARGS + ["--draft-head-q4"], {"STRATA_POLY_CPU_SPIN_US": "500"}),
        ("g_v5900_q4head_win8_m8", BASE_ARGS + ["--draft-head-q4", "--window", "8", "--mtp-window", "8"], {}),
        ("g_v5900_q4head_mega", BASE_ARGS + ["--draft-head-q4"], {"STRATA_POLY_MEGA_GRAPH": "1"}),
        # HIP RDNA3 kernel/overlap flags
        ("g_hip_fused_qkv", BASE_ARGS + ["--draft-head-q4"], {"STRATA_POLY_HIP_FUSED_QKV": "1"}),
        ("g_hip_shexp_ov", BASE_ARGS + ["--draft-head-q4"], {"STRATA_POLY_HIP_SHEXP_OVERLAP": "1"}),
        ("g_hip_gdn_z_ov", BASE_ARGS + ["--draft-head-q4"], {"STRATA_POLY_HIP_GDN_Z_OVERLAP": "1"}),
        ("g_hip_qsa_fast", BASE_ARGS + ["--draft-head-q4"], {"STRATA_QSA_HIP_FAST": "1"}),
        ("g_hip_fast_dec", BASE_ARGS + ["--draft-head-q4"], {"STRATA_HIP_FAST_DEC": "1"}),
        ("g_hip_res16", BASE_ARGS + ["--draft-head-q4"], {"STRATA_POLY_HIP_RES16": "1"}),
        ("g_hip_grouped", BASE_ARGS + ["--draft-head-q4"], {"STRATA_POLY_HIP_GROUPED": "1"}),
        ("g_hip_exp8", BASE_ARGS + ["--draft-head-q4"], {"STRATA_HIP_EXP8": "1"}),
        ("g_hip_all_ov", BASE_ARGS + ["--draft-head-q4"], {
            "STRATA_POLY_HIP_FUSED_QKV": "1",
            "STRATA_POLY_HIP_SHEXP_OVERLAP": "1",
            "STRATA_POLY_HIP_GDN_Z_OVERLAP": "1",
            "STRATA_QSA_HIP_FAST": "1",
            "STRATA_HIP_FAST_DEC": "1",
        }),
        # Cache-aware tail routing (keeps top-2 unbiased!)
        ("g_cb_r2_b0.8", BASE_ARGS + ["--draft-head-q4", "--cache-bias-from-rank", "2", "--cache-bias", "0.8"], {}),
        ("g_cb_r2_b1.2", BASE_ARGS + ["--draft-head-q4", "--cache-bias-from-rank", "2", "--cache-bias", "1.2"], {}),
        ("g_cb_r2_b1.6", BASE_ARGS + ["--draft-head-q4", "--cache-bias-from-rank", "2", "--cache-bias", "1.6"], {}),
        ("g_cb_r2_b1.2_sk0.03", BASE_ARGS + ["--draft-head-q4", "--cache-bias-from-rank", "2", "--cache-bias", "1.2", "--skip-weight", "0.03", "--tail-renorm"], {}),
        ("g_cb_r2_b1.2_sk0.05", BASE_ARGS + ["--draft-head-q4", "--cache-bias-from-rank", "2", "--cache-bias", "1.2", "--skip-weight", "0.05", "--tail-renorm"], {}),
        ("g_cb_r2_b1.6_sk0.04", BASE_ARGS + ["--draft-head-q4", "--cache-bias-from-rank", "2", "--cache-bias", "1.6", "--skip-weight", "0.04", "--tail-renorm"], {}),
        # Dynamic tail routing with --no-graphs + swaps (compare against graphs)
        ("ng_v6100_q4head_cb1.2", BASE_NOGRAPH + ["--draft-head-q4", "--cache-bias-from-rank", "2", "--cache-bias", "1.2"], {}),
        # Cached T-MAC LUT (native lossless + q2 fast)
        ("g_cold_lut_native", BASE_ARGS + ["--draft-head-q4", "--cold-lut", "--cold-lut-cache", at.LUT_NATIVE], {}),
        ("g_cold_q2_lut_cb1.2", BASE_ARGS + ["--draft-head-q4", "--cold-q2-lut", "--cold-lut-cache", at.LUT_Q2, "--cache-bias-from-rank", "2", "--cache-bias", "1.2"], {}),
    ]

    for name, args, env_ex in configs:
        r = at.run_one(name, args, env_ex, prompt_key="ru_astar", max_new=256, timeout=180)
        results.append(r)
        print(at.fmt(r), flush=True)

    out_path = at.BASE / "autotune_sweep2.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {len(results)} results to {out_path}")

    # Top 8 summary
    ok = [r for r in results if r.get("ok")]
    ok.sort(key=lambda x: -x["gen_tps"])
    print("\n=== TOP 8 ===")
    for r in ok[:8]:
        print(at.fmt(r))


if __name__ == "__main__":
    main()
