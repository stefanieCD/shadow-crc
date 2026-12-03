# -*- coding: utf-8 -*-
"""
V5 Supplementary Experiments (Locked Seeds, Zero Re-Tuning):
  1) CRC Risk Budget Pareto Sweep: alpha in {0.02, 0.05, 0.08, 0.12, 1.0(NoGate)}
     on 3 representative locked regimes:
       - SEARCH d=10 l=0.0 (160 locked seeds 9000..9159)
       - RESCUE d=15 l=0.5 (160 locked seeds 9000..9159)
       - RESCUE d=10 replay (100 locked seeds 9200..9299, zero re-cal from benign d=10)
     Demonstrates empirical risk strictly tracking the target budget alpha while
     completion-time speedup smoothly traces the Risk-Efficiency Pareto frontier.
  2) Per-Agent Per-Slot Wall-Clock Decision Latency Benchmark (ms/agent/slot):
     GOSC_Std vs V4_Ours_Full_CRC vs V5_Ours_Full_CRC.
"""
import json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import shadow_crc  # noqa: F401
RERUN = ROOT / "results" / "rerun"

from shadow_crc.v2_crc_core import calibrate_seed_level_crc
from shadow_crc.v4_core import calibrate_conformal_radii
from shadow_crc.external import run_v4_ep
from experiments.run_v5_phase_a_locked import run_v5_locked_ep


def fanout_ep(jobs, n_workers=8):
    chunks = [jobs[i::n_workers] for i in range(n_workers)]
    procs = []
    for ch in chunks:
        if not ch: continue
        p = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        p.stdin.write(json.dumps(ch))
        p.stdin.flush()
        p.stdin.close()
        procs.append(p)
    res = []
    for p in procs:
        out = p.stdout.read()
        err = p.stderr.read()
        p.wait()
        if p.returncode != 0:
            raise RuntimeError(f"Worker failed: {err}")
        res.extend(json.loads(out))
    return res


def benchmark_latency():
    """Single-threaded wall-clock latency per agent-slot across 20 episodes."""
    seeds = list(range(9000, 9020))
    q_rad = {0: 5.0, 1: 10.0, 2: 14.0, 3: 24.0}
    out = {}
    for task, dl, ls in [("search", 10, 0.0), ("rescue", 15, 0.5)]:
        key = f"{task}_d{dl}_l{ls}"
        out[key] = {}
        for name, fn in [
            ("GOSC_Std", lambda s: run_v4_ep((task, dl, ls, "none", s, "GOSC_Std", None, 0.0))),
            ("V4_Ours_Full_CRC", lambda s: run_v4_ep((task, dl, ls, "none", s, "V4_Ours_Full_CRC", q_rad, 0.18))),
            ("V5_Ours_Full_CRC", lambda s: run_v5_locked_ep((task, dl, ls, "none", s, "V5_Ours_Full_CRC", q_rad, 0.57))),
        ]:
            t0 = time.perf_counter()
            tot_slots = 0
            for s in seeds:
                r = fn(s)
                tot_slots += int(r["T"])
            dt = time.perf_counter() - t0
            # 6 agents per slot
            ms_per_slot = (dt / max(1, tot_slots)) * 1000.0
            ms_per_agent_slot = ms_per_slot / 6.0
            out[key][name] = {
                "total_sec_20eps": round(dt, 3),
                "total_slots": tot_slots,
                "ms_per_team_slot": round(ms_per_slot, 3),
                "ms_per_agent_slot": round(ms_per_agent_slot, 3),
            }
            print(f"  [LATENCY {key:15s}] {name:18s}: {ms_per_agent_slot:5.3f} ms/agent/slot ({ms_per_slot:5.2f} ms/slot)", flush=True)
    return out


if __name__ == "__main__":
    if "--worker" in sys.argv:
        payload = json.loads(sys.stdin.read())
        sys.stdout.write(json.dumps([run_v5_locked_ep(tuple(j)) for j in payload]))
        sys.exit(0)

    t0 = time.perf_counter()
    CAL_SEEDS = list(range(8000, 8150))
    ALPHAS = [0.02, 0.05, 0.08, 0.12, 1.0]

    print("=== 1) SINGLE-THREADED COMPUTE LATENCY BENCHMARK ===", flush=True)
    lat = benchmark_latency()

    print("\n=== 2) CRC RISK-EFFICIENCY PARETO SWEEP (LOCKED SEEDS) ===", flush=True)
    REGIMES = [
        ("search", 10, 0.0, "none", 0.0, list(range(9000, 9160))),
        ("rescue", 15, 0.5, "none", 0.5, list(range(9000, 9160))),
        ("rescue", 10, 0.2, "replay", 0.0, list(range(9200, 9300))),
    ]
    pareto_out = []
    for task, dl, ls, atk, cal_ls, test_seeds in REGIMES:
        t1 = time.perf_counter()
        cals = fanout_ep([(task, dl, cal_ls, "none", s, "V5_CAL", None, 0.0) for s in CAL_SEEDS], n_workers=8)
        bins = {b: [x for c in cals for x in c["res_bins"][str(b)]] for b in range(4)}
        q_rad = calibrate_conformal_radii(bins, alpha_cov=0.10)
        traces = [c["cal_trace"] for c in cals]

        # Run GOSC_Std + each alpha
        jobs = [(task, dl, ls, atk, s, "GOSC_Std", None, 0.0) for s in test_seeds]
        lam_map = {}
        for alp in ALPHAS:
            if alp >= 1.0:
                lm, cr = 0.0, 1.0
                m = "V5_NoGate"
            else:
                lm, cr = calibrate_seed_level_crc(traces, alpha=alp, grid_steps=201)
                m = f"V5_a{int(round(alp*100)):02d}"
            lam_map[m] = (alp, float(lm), float(cr))
            jobs += [(task, dl, ls, atk, s, m, q_rad, float(lm)) for s in test_seeds]

        rows = fanout_ep(jobs, n_workers=8)
        std_rows = sorted([r for r in rows if r["mode"] == "GOSC_Std"], key=lambda x: x["seed"])
        base = np.array([r["T"] for r in std_rows], dtype=float)
        print(f"\n  [{task.upper():6s} d={dl:2d} l={ls:.1f} atk={atk:6s}, n={len(test_seeds)}] ({time.perf_counter()-t1:.1f}s)", flush=True)
        pts = []
        for m, (alp, lm, cr) in lam_map.items():
            rs = sorted([r for r in rows if r["mode"] == m], key=lambda x: x["seed"])
            T = np.array([r["T"] for r in rs], dtype=float)
            diff = T - base
            ci = 1.96 * diff.std(ddof=1) / math.sqrt(len(diff))
            rsk = float(np.mean([r["risk"] for r in rs]))
            adp = float(np.mean([r["adopt"] for r in rs])) * 100.0
            swr = float(np.mean([r.get("sw_ret", 0.0) for r in rs]))
            cov = float(np.mean([r["cov"] for r in rs])) * 100.0
            pts.append({
                "mode": m, "alpha": alp, "lam_hat": lm, "cal_risk": cr,
                "mean_T": float(T.mean()), "delta_T": float(diff.mean()), "ci95": float(ci),
                "test_risk": rsk, "adopt_pct": adp, "sw_ret_pct": swr, "cov_pct": cov,
            })
            print(f"    alpha={alp:4.2f} (lam={lm:.3f}) | dT={diff.mean():+6.2f}±{ci:4.2f} | risk={rsk:.4f} | adp={adp:5.1f}% (sw={swr:4.1f}%) | cov={cov:4.1f}%", flush=True)
        pareto_out.append({"task": task, "dl": dl, "ls": ls, "attack": atk, "n_seeds": len(test_seeds), "points": pts})

    RERUN.mkdir(parents=True, exist_ok=True)
    out_path = RERUN / "v5_pareto_and_latency.json"
    out_path.write_text(json.dumps({"latency": lat, "pareto": pareto_out, "elapsed": time.perf_counter() - t0}, indent=2))
    print(f"\nWrote {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)
