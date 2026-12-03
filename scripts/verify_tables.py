#!/usr/bin/env python3
"""Reprint Tables II-VI from checked-in JSON and bit-check V4 baselines.

No episode is simulated and no model weights are loaded. Exit status is 0 only
when GOSC standard on Phase A-1 and Phase A-2, and ContCoop2D Baseline_Stale,
match ``results/baselines_v4`` on every shared statistic.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BASE = RES / "baselines_v4"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def print_method(prefix, name, stats):
    mean_t = stats.get("mean_T")
    delta = stats.get("delta_T")
    ci = stats.get("ci95")
    p_raw = stats.get("p_raw")
    p_holm = stats.get("p_holm")
    risk = stats.get("test_harmful_risk", stats.get("risk", stats.get("test_risk")))
    cov = stats.get("conformal_cov_pct", stats.get("cov_pct"))
    parts = [f"{prefix}{name}"]
    if mean_t is not None:
        parts.append(f"mean_T={mean_t:.6f}")
    if delta is not None:
        parts.append(f"delta_T={delta:+.6f}")
    if ci is not None:
        parts.append(f"ci95={ci:.6f}")
    if p_raw is not None:
        parts.append(f"p={p_raw:.6g}")
    if p_holm is not None:
        parts.append(f"p_holm={p_holm:.6g}")
    if risk is not None:
        parts.append(f"risk={risk:.6f}")
    if cov is not None:
        parts.append(f"cov={cov:.4f}%")
    if "saved_pct" in stats:
        parts.append(f"saved={stats['saved_pct']:.4f}%")
    if "delta_prm_pct" in stats:
        parts.append(f"delta_prm_pct={stats['delta_prm_pct']:+.4f}")
    if "delta_tok_pct" in stats:
        parts.append(f"delta_tok_pct={stats['delta_tok_pct']:+.4f}")
    if "prompt_tok_per_call" in stats:
        parts.append(f"prompt_tok={stats['prompt_tok_per_call']:.4f}")
    if "prompt_tok" in stats:
        parts.append(f"prompt_tok={stats['prompt_tok']:.4f}")
    print("  " + " ".join(parts))


def index_rows(rows, keyfn):
    out = {}
    for row in rows:
        key = keyfn(row)
        if key in out:
            raise SystemExit(f"duplicate scenario key {key}")
        out[key] = row
    return out


def bit_equal(left, right, label):
    """Exact match of shared JSON values. Extra keys on one side are reported."""
    shared = sorted(set(left) & set(right))
    only_l = sorted(set(left) - set(right))
    only_r = sorted(set(right) - set(left))
    mismatches = []
    for key in shared:
        if left[key] != right[key] or json.dumps(left[key]) != json.dumps(right[key]):
            mismatches.append(key)
    status = "PASS" if not mismatches else "FAIL"
    extra = ""
    if only_l or only_r:
        extra = f" extra_left={only_l or '-'} extra_right={only_r or '-'}"
    print(f"  BIT-LEVEL {status}: {label} shared={len(shared)} mismatched={mismatches or '-'}{extra}")
    return not mismatches


def check_gosc(v5_rows, v4_rows, keyfn, title):
    v5 = index_rows(v5_rows, keyfn)
    v4 = index_rows(v4_rows, keyfn)
    ok = True
    if set(v5) != set(v4):
        print(f"  BIT-LEVEL FAIL: {title} scenario keys differ {sorted(set(v5) ^ set(v4))}")
        ok = False
    for key in sorted(set(v5) & set(v4)):
        ok = bit_equal(v5[key]["methods"]["GOSC_Std"], v4[key]["methods"]["GOSC_Std"], f"{title} {key} GOSC_Std") and ok
    return ok


def check_stale(v5_rows, v4_rows):
    v5 = index_rows(v5_rows, lambda row: row["scenario"])
    v4 = index_rows(v4_rows, lambda row: row["scenario"])
    ok = True
    if set(v5) != set(v4):
        print(f"  BIT-LEVEL FAIL: ContCoop2D scenario keys differ {sorted(set(v5) ^ set(v4))}")
        ok = False
    for key in sorted(set(v5) & set(v4)):
        ok = bit_equal(
            v5[key]["methods"]["Baseline_Stale"],
            v4[key]["methods"]["Baseline_Stale"],
            f"ContCoop2D {key} Baseline_Stale",
        ) and ok
    return ok


def table_discrete(title, rows, label_fn):
    print(f"\n=== {title} ===")
    for row in rows:
        print(label_fn(row))
        for name, stats in row["methods"].items():
            print_method("  ", name, stats)


def main():
    a1 = load(RES / "v5_frozen_final_a1.json")
    a2 = load(RES / "v5_frozen_final_a2.json")
    cont = load(RES / "v5_cont2d_locked_120seeds.json")
    pareto = load(RES / "v5_pareto_and_latency.json")
    phase_b = load(RES / "v5_phase_b_local_mlx.json")
    cont_llm = load(RES / "v5_cont2d_llm_mlx.json")
    v4_a1 = load(BASE / "v4_frozen_final_a1.json")
    v4_a2 = load(BASE / "v4_frozen_final_a2.json")
    v4_cont = load(BASE / "ccfa_stage3_cont2d_120seeds.json")

    table_discrete(
        "Table II: discrete benign locked Phase A-1 (mean / delta_T / 95% CI / p / risk / coverage)",
        a1,
        lambda row: f"[search/rescue {row['task']} d={row['dl_delay']} l={row['dl_loss']} lam={row['lam_hat']:.4f} cal_risk={row['cal_emp_risk']:.6f}]",
    )
    table_discrete(
        "Table III: discrete attack locked Phase A-2 (mean / delta_T / 95% CI / p / risk / coverage)",
        a2,
        lambda row: f"[{row['task']} attack={row['attack']} lam={row['lam_hat']:.4f}]",
    )
    table_discrete(
        "Table IV: ContCoop2D locked 120 seeds (mean / delta_T / 95% CI / p / risk / coverage)",
        cont,
        lambda row: f"[{row['scenario']} fixed_lam_d8={row['fixed_lam_d8']:.4f}]",
    )

    print("\n=== Table V: CRC risk-efficiency Pareto and decision latency ===")
    for regime in pareto["pareto"]:
        print(f"[{regime['task']} d={regime['dl']} l={regime['ls']} attack={regime['attack']} n={regime['n_seeds']}]")
        for point in regime["points"]:
            print(
                f"  {point['mode']:12s} alpha={point['alpha']:.2f} mean_T={point['mean_T']:.6f} "
                f"delta_T={point['delta_T']:+.6f} ci95={point['ci95']:.6f} "
                f"risk={point['test_risk']:.6f} cov={point['cov_pct']:.4f}% "
                f"cal_risk={point['cal_risk']:.6f} lam={point['lam_hat']:.4f}"
            )
    print("[latency ms/agent/slot]")
    for regime, methods in pareto["latency"].items():
        for name, stats in methods.items():
            print(
                f"  {regime} {name}: ms_per_agent_slot={stats['ms_per_agent_slot']:.4f} "
                f"ms_per_team_slot={stats['ms_per_team_slot']:.4f} "
                f"total_slots={stats['total_slots']} total_sec_20eps={stats['total_sec_20eps']:.4f}"
            )

    print("\n=== Table VI: frozen-LLM discrete Phase B and ContCoop2D LLM ===")
    for block in phase_b["summaries"]:
        print(f"[{block['model']} {block['setting']} n={block['n_seeds']}]")
        for name, stats in block["methods"].items():
            print_method("  ", name, stats)
    for block in cont_llm["summaries"]:
        print(f"[cont2d {block['model']} n={block['n_seeds']}]")
        for name, stats in block["methods"].items():
            print_method("  ", name, stats)

    print("\n=== Bit-level checks against results/baselines_v4 ===")
    ok = True
    ok = check_gosc(
        a1, v4_a1,
        lambda row: (row["task"], int(row["dl_delay"]), float(row["dl_loss"])),
        "A-1",
    ) and ok
    ok = check_gosc(
        a2, v4_a2,
        lambda row: (row["task"], row["attack"]),
        "A-2",
    ) and ok
    ok = check_stale(cont, v4_cont) and ok
    if not ok:
        print("BIT-LEVEL CHECKS FAILED")
        return 1
    print("BIT-LEVEL CHECKS PASSED (GOSC standard on A-1 and A-2; ContCoop2D Baseline_Stale)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
