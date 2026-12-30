import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import autotune as at


def warmup_profile():
    print("=== WARMING UP qwen4-rx7600.prof (RU + CODE + EN) ===")
    for pk in ("ru_astar", "ru_arch", "en_json"):
        r = at.run_one(
            f"warmup_{pk}",
            ["--no-graphs", "--max-vram-mib", "6050", "--expert-swaps", "64", "--threads", "12"],
            {"STRATA_QSA_HIP_FAST": "1"},
            prompt_key=pk,
            max_new=256,
            timeout=120,
        )
        print(at.fmt(r), flush=True)


def main():
    warmup_profile()
    print("\n=== CHAMPIONSHIP COMBO BENCHMARK (3 REAL TASKS EACH) ===")
    qsa = {"STRATA_QSA_HIP_FAST": "1"}
    combos = [
        ("lossless_v6050_t12_q4h_qsa", ["--max-vram-mib", "6050", "--expert-swaps", "0", "--threads", "12", "--draft-head-q4"], qsa),
        ("lossless_v6050_t10_q4h_qsa", ["--max-vram-mib", "6050", "--expert-swaps", "0", "--threads", "10", "--draft-head-q4"], qsa),
        ("lossless_v6050_t10_noq4_qsa", ["--max-vram-mib", "6050", "--expert-swaps", "0", "--threads", "10"], qsa),
        ("turbo_b1.2_sk0.05_t12_q4h", ["--max-vram-mib", "6050", "--expert-swaps", "0", "--threads", "12", "--draft-head-q4", "--cache-bias-from-rank", "2", "--cache-bias", "1.2", "--skip-weight", "0.05", "--tail-renorm"], qsa),
        ("turbo_b1.2_sk0.05_t10_q4h", ["--max-vram-mib", "6050", "--expert-swaps", "0", "--threads", "10", "--draft-head-q4", "--cache-bias-from-rank", "2", "--cache-bias", "1.2", "--skip-weight", "0.05", "--tail-renorm"], qsa),
        ("turbo_b1.2_sk0.05_t10_noq4", ["--max-vram-mib", "6050", "--expert-swaps", "0", "--threads", "10", "--cache-bias-from-rank", "2", "--cache-bias", "1.2", "--skip-weight", "0.05", "--tail-renorm"], qsa),
        ("turbo_b1.2_sk0.06_t10_noq4", ["--max-vram-mib", "6050", "--expert-swaps", "0", "--threads", "10", "--cache-bias-from-rank", "2", "--cache-bias", "1.2", "--skip-weight", "0.06", "--tail-renorm"], qsa),
        ("turbo_b1.4_sk0.05_t10_noq4", ["--max-vram-mib", "6050", "--expert-swaps", "0", "--threads", "10", "--cache-bias-from-rank", "2", "--cache-bias", "1.4", "--skip-weight", "0.05", "--tail-renorm"], qsa),
        ("turbo_b1.2_sk0.05_v5950_t10", ["--max-vram-mib", "5950", "--expert-swaps", "0", "--threads", "10", "--cache-bias-from-rank", "2", "--cache-bias", "1.2", "--skip-weight", "0.05", "--tail-renorm"], qsa),
    ]

    all_res = []
    summaries = []
    for name, args, env_ex in combos:
        t_list = []
        for pk, mn in [("ru_astar", 384), ("ru_arch", 256), ("en_json", 320)]:
            r = at.run_one(name, args, env_ex, prompt_key=pk, max_new=mn, timeout=150)
            all_res.append(r)
            print(at.fmt(r), flush=True)
            if r.get("ok"):
                t_list.append(r)
        if t_list:
            avg_gen = sum(x["gen_tps"] for x in t_list) / len(t_list)
            avg_hit = sum(x["vram_hit_pct"] for x in t_list) / len(t_list)
            avg_acc = sum(x["draft_pct"] for x in t_list) / len(t_list)
            py_oks = [x["py_ok"] for x in t_list if x["py_ok"] is not None]
            pg = sum(x["pressure_events"] for x in t_list)
            summaries.append({
                "name": name,
                "avg_gen_tps": round(avg_gen, 2),
                "avg_hit_pct": round(avg_hit, 1),
                "avg_acc_pct": round(avg_acc, 1),
                "py_oks": py_oks,
                "pressure_total": pg,
                "args": args,
                "env": env_ex,
            })
            print(f"  ==> SUMMARY {name:30s} AVG_GEN={avg_gen:6.2f} t/s | AVG_HIT={avg_hit:4.1f}% | AVG_ACC={avg_acc:4.1f}% | py={py_oks} | pguard={pg}\n", flush=True)

    summaries.sort(key=lambda x: -x["avg_gen_tps"])
    out = {"summaries": summaries, "runs": all_res}
    out_path = at.BASE / "autotune_combo.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== FINAL RANKING ===")
    for s in summaries:
        print(f"  {s['name']:30s} AVG={s['avg_gen_tps']:6.2f} t/s | HIT={s['avg_hit_pct']:4.1f}% | ACC={s['avg_acc_pct']:4.1f}% | py={s['py_oks']} | pg={s['pressure_total']}")


if __name__ == "__main__":
    main()
