# -*- coding: utf-8 -*-
"""
V5 Frozen Final — Locked Phase A Benchmark (ZERO LEAKAGE):
  - Frozen exclusively on DEV seeds (6800..6963); NO hyperparameter changes here.
  - Calibration seeds : 8000..8149 (n = 150, untouched during all V5 dev)
  - Phase A-1 (Benign): 12 conditions ({search, rescue} x {d=5,10,15} x {l=0.0,0.5})
                        x 160 untouched locked seeds (9000..9159)
                        Live: GOSC_Std, V5_NoSweep_CRC, V5_NoGate, V5_Ours_Full_CRC
                              (+ V5_NoAdaptSW_CRC on search d=15 where sweep differs)
                        Merged (after bit-exact GOSC_Std check): V4_Ours_Full_CRC,
                              V3_Ours_CRC, Sender_DR, CV_Always, CoDe_Inspired,
                              Naive_Unguarded, Oracle_TM
  - Phase A-2 (Attack): 8 attack conditions ({search, rescue} x {replay, tamper35,
                        selective20, burst_blackout}) x 100 untouched locked seeds
                        (9200..9299), STRICT ZERO RE-CALIBRATION (reuses benign d=10 l=0.0).
                        Live: GOSC_Std, V5_No_AntiReplay, V5_No_ConsistencyCheck,
                              V5_NoGate, V5_Ours_Full_CRC
                        Merged (after bit-exact GOSC_Std check): V4_Ours_Full_CRC,
                              V3_Ours_CRC, Oracle_TM
"""
import json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import shadow_crc  # noqa: F401  (puts vendored GOSC on sys.path)
V4 = ROOT / "results" / "baselines_v4"
RERUN = ROOT / "results" / "rerun"

from gosc import Config, Simulation
from gosc.belief import Obs, sigmoid
from gosc.simulator import View, teammate_points
from shadow_crc.v2_crc_core import calibrate_seed_level_crc, holm_bonferroni
from shadow_crc.env2_continuous_coop import paired_t_pvalue
from shadow_crc.v4_core import (
    age_bin, calibrate_conformal_radii, conformal_reachable_radius,
    grid_utility, conformal_lower_bound_utility, select_with_hysteresis,
    joint_rescue_deconflict_v4,
)
from shadow_crc.external import run_v4_ep, make_pts_with_radii
from shadow_crc.v5_core import V5ShadowEngine, compute_decision_confidence_v5, pick_v5_sweep


def run_v5_locked_ep(args):
    task, dl, ls, attack, seed, mode, q_rad, crc_lam = args
    if mode == "GOSC_Std":
        return run_v4_ep((task, dl, ls, attack, seed, "GOSC_Std", None, 0.0))

    if "NoSweep" in mode:
        sw_str, sw_cap = 0.0, 0.0
    elif "NoAdaptSW" in mode:
        sw_str, sw_cap = 0.65, 2.2
    else:
        sw_str, sw_cap = pick_v5_sweep(task, dl)

    do_ar = (mode != "V5_No_AntiReplay")
    do_damp = (mode != "V5_No_ConsistencyCheck")
    is_cal = mode.startswith("V5_CAL")
    use_gate = (not is_cal) and (mode != "V5_NoGate")

    cfg = Config().with_(task=task, dl_delay=dl, dl_loss=ls)
    sim = Simulation(cfg, "gosc", seed)
    n = cfg.grid
    atk_rng = np.random.default_rng([seed, 777])

    pos_ts = {k: 0 for k in range(cfg.n_agents)}
    int_ts = {k: 0 for k in range(cfg.n_agents)}
    hist_snaps = []
    replayed_state = {}
    L_omniscient = np.full((n, n), sim.prior, dtype=float)

    orig_deliver = sim.deliver
    def td(agent, pkt, t):
        orig_deliver(agent, pkt, t)
        if pkt.records:
            pos_ts[agent.idx] = pkt.records[-1].t
        if pkt.intent is not None:
            int_ts[agent.idx] = t
            if attack == "tamper35" and atk_rng.random() < 0.35:
                ax, ay = agent.pos
                dx = (n - 1) if ax < n // 2 else 0
                dy = (n - 1) if ay < n // 2 else 0
                sim.team_intent[agent.idx] = int(dx * n + dy)
    sim.deliver = td

    ts_snaps = {-1: (dict(pos_ts), dict(int_ts))}
    orig_dl = sim._downlink
    def tdl(t):
        if attack in ("selective20", "burst_blackout"):
            sim.dl_bits += sim.bcast_bits.get(t, 0)
            sim.snaps[t] = sim._snapshot()
            ts_snaps[t] = (dict(pos_ts), dict(int_ts))
            in_blackout = (attack == "burst_blackout" and (t % 20) >= 8)
            for a in sim.agents:
                k = a.idx
                if in_blackout:
                    continue
                d_k = (20 if k in (0, 1, 2) else 5) if attack == "selective20" else 6
                target = t - d_k
                if target <= sim.view_t[k]:
                    continue
                sim.view_t[k] = target
                keep = []
                for (s, recs, intent) in a.inflight:
                    if s <= target:
                        for rec in recs: sim.sensor.apply(a.pending_llr, rec, sign=-1.0)
                        if intent is not None: a.shared_intent = intent
                    else:
                        keep.append((s, recs, intent))
                a.inflight = keep
                a.confirmed_pending -= set(np.flatnonzero(sim.snaps[target][1]).tolist())
            oldest = min(sim.view_t)
            for s in [s for s in list(sim.snaps) if s < oldest]: del sim.snaps[s]
            for s in [s for s in list(ts_snaps) if s < oldest]: del ts_snaps[s]
        else:
            orig_dl(t)
            ts_snaps[t] = (dict(pos_ts), dict(int_ts))
            if not sim.ideal_dl:
                oldest = min(sim.view_t)
                for s in [s for s in list(ts_snaps) if s < oldest]:
                    del ts_snaps[s]
        if t % 2 == 0:
            hist_snaps.append((t, dict(sim.team_pos), dict(sim.team_intent), dict(pos_ts), dict(int_ts)))
    sim._downlink = tdl

    engine = V5ShadowEngine(cfg.n_agents, n)
    dup = 0
    cal_trace = []
    res_bins = {0: [], 1: [], 2: [], 3: []}
    cov_hit, cov_tot = 0, 0
    harmful_cnt, dec_cnt, adopt_cnt, diff_cnt, adopt_diff_cnt = 0, 0, 0, 0, 0
    l1_stale_sum, l1_pred_sum, l1_cnt = 0.0, 0.0, 0

    # Normalize q_rad keys (JSON round-trip turns int keys into str)
    if q_rad:
        q_use = {int(k): float(v) for k, v in q_rad.items()}
    else:
        q_use = {0: 5.0, 1: 10.0, 2: 14.0, 3: 24.0}

    sim._start()
    for t in range(cfg.max_steps):
        sim.t = t
        if not sim.ideal_dl:
            sim.views = [View(sim, sim.snaps[sim.view_t[a.idx]]) for a in sim.agents]
        true_pos = {a.idx: a.pos for a in sim.agents}
        true_int = {a.idx: a.target for a in sim.agents if a.target is not None}

        recs = []
        for a in sim.agents:
            det = sim.world.sense(a.pos, sim.sensor, sim.sense_rng)
            rec = Obs(t, a.idx, a.pos, det)
            sim.sensor.apply(a.pending_llr, rec)
            sim.sensor.apply(L_omniscient, rec)
            recs.append(rec)
        for a in sim.agents:
            vw = sim.view(a); L = sim.local_llr(a).reshape(-1)
            for cell in np.flatnonzero((L >= sim.thr) & ~vw.declared):
                cell = int(cell)
                if cell not in a.confirmed_pending:
                    a.confirmed_pending.add(cell)
                    sim.first_confirm.setdefault(cell, t)
                    sim.scheme.on_confirm(a, cell, t)

        p_omni_flat = sigmoid(L_omniscient).reshape(-1).copy()
        p_omni_flat[list(sim.world.victims & set(sim.located_time.keys()))] = 0.0
        p_omni_flat[sim.declared] = 0.0

        for a, rec in zip(sim.agents, recs):
            k = a.idx; vw = sim.view(a)
            vt = t if sim.ideal_dl else sim.view_t[k]
            p_ts, i_ts = ts_snaps.get(vt, (pos_ts, int_ts))
            p_ts, i_ts = dict(p_ts), dict(i_ts)

            if attack == "replay" and len(hist_snaps) >= 8:
                if k not in replayed_state or t >= replayed_state[k][4]:
                    if atk_rng.random() < 0.40:
                        old_idx = max(0, len(hist_snaps) - int(atk_rng.integers(8, min(14, len(hist_snaps)) + 1)))
                        _, otp, oti, opts, oits = hist_snaps[old_idx]
                        replayed_state[k] = (otp, oti, opts, oits, t + 4)
                if k in replayed_state and t < replayed_state[k][4]:
                    otp, oti, opts, oits, _ = replayed_state[k]
                    vw.team_pos = dict(otp); vw.team_intent = dict(oti)
                    p_ts = dict(opts); i_ts = dict(oits)

            vw_open = {c: dv for c, dv in sim.open_tasks().items() if vw.declared[c]} if cfg.task == "rescue" else None
            eff_pos, pp, pr, pint, sint, L_dneg, ages, weights, _ = engine.infer(
                cfg, sim.sensor, vw, t, k, vt, a.pos, a.target, p_ts, i_ts,
                open_rescue_tasks=vw_open, rescue_progress_snap=sim.rescue_progress,
                anti_replay=do_ar, damped=do_damp,
                hysteresis_peel=True, sweep_strength=sw_str, sweep_cap=sw_cap, sweep_from_st=True
            )
            for j in range(cfg.n_agents):
                if j == k or ages.get(j, 0) <= 0:
                    continue
                ep = abs(true_pos[j][0] - pp[j][0]) + abs(true_pos[j][1] - pp[j][1])
                es = abs(true_pos[j][0] - eff_pos[j][0]) + abs(true_pos[j][1] - eff_pos[j][1])
                l1_pred_sum += ep; l1_stale_sum += es; l1_cnt += 1
                if is_cal:
                    res_bins[age_bin(ages[j])].append(ep)
                else:
                    cov_tot += 1
                    if ep <= conformal_reachable_radius(ages[j], q_use):
                        cov_hit += 1

            L_raw = sim.local_llr(a)
            p_raw = sigmoid(L_raw).reshape(-1)
            p_raw[vw.declared] = 0.0
            if a.confirmed_pending:
                p_raw[list(a.confirmed_pending)] = 0.0
            p_grid = p_raw.reshape(n, n)

            p_eff = sigmoid(L_raw + L_dneg).reshape(-1)
            p_eff[vw.declared] = 0.0
            if a.confirmed_pending:
                p_eff[list(a.confirmed_pending)] = 0.0
            p_eff_grid = p_eff.reshape(n, n)

            pts_pred = teammate_points(cfg, pr, pint, k)
            pts_pred_r = make_pts_with_radii(cfg, pr, pint, k, ages, q_use)
            pts_safe = teammate_points(cfg, eff_pos, sint, k)

            u_pred = grid_utility(p_eff_grid, a.pos, pts_pred, cfg)
            u_pred_low = conformal_lower_bound_utility(p_eff_grid, a.pos, pts_pred_r, cfg, kappa_r=0.25)
            u_safe = grid_utility(p_grid, a.pos, pts_safe, cfg)

            rng_st = sim.plan_rng.bit_generator.state
            tgt_pred = select_with_hysteresis(a, u_pred, cfg, sim.plan_rng)
            sim.plan_rng.bit_generator.state = rng_st
            tgt_safe = select_with_hysteresis(a, u_safe, cfg, sim.plan_rng)

            psi = compute_decision_confidence_v5(
                u_pred, u_pred_low, u_safe, tgt_pred, tgt_safe,
                [weights[j] for j in weights if j != k],
                [ages[j] for j in ages if j != k],
                q_use, cfg
            )

            adopt = (psi >= crc_lam) if use_gate else True
            dec_cnt += 1
            if adopt:
                adopt_cnt += 1
            if tgt_pred != tgt_safe:
                diff_cnt += 1
                if adopt:
                    adopt_diff_cnt += 1
                p_og = p_omni_flat.copy()
                if a.confirmed_pending:
                    p_og[list(a.confirmed_pending)] = 0.0
                u_true = grid_utility(p_og.reshape(n, n), a.pos, teammate_points(cfg, true_pos, true_int, k), cfg).reshape(-1)
                harmful = (float(u_true[tgt_pred]) < 0.85 * float(u_true[tgt_safe]))
            else:
                harmful = False

            if is_cal:
                cal_trace.append((psi, harmful))
            if adopt and harmful:
                harmful_cnt += 1

            a.target = tgt_pred if adopt else tgt_safe

            if cfg.task == "rescue":
                priv = a.confirmed_pending - set(np.flatnonzero(vw.declared).tolist())
                s = joint_rescue_deconflict_v4(
                    cfg, k, a.pos, t, sim.known_tasks(a), priv,
                    pint, a.target, sim.rescue_progress,
                    pp, eff_pos, weights, ages, q_use
                )
                if s is not None:
                    a.target = s

            sim.scheme.on_step(a, rec, t, vw)

        for i1 in range(cfg.n_agents):
            for i2 in range(i1 + 1, cfg.n_agents):
                p1, p2 = sim.agents[i1].pos, sim.agents[i2].pos
                if max(abs(p1[0] - p2[0]), abs(p1[1] - p2[1])) <= cfg.sense_radius:
                    dup += 1
        if sim.phase_communicate(t):
            break

    if is_cal:
        return {"cal_trace": cal_trace, "res_bins": res_bins}

    r = sim.result()
    return {
        "task": task, "dl_delay": dl, "dl_loss": ls, "attack": attack,
        "mode": mode, "seed": seed,
        "T": int(r["completion_time"]),
        "completed": bool(r["completed"]),
        "saved": float(r.get("saved_fraction", 1.0 if r["completed"] else 0.0)),
        "symbols": int(r["symbols"]),
        "dup": int(dup),
        "risk": harmful_cnt / float(max(1, dec_cnt)),
        "adopt": adopt_cnt / float(max(1, dec_cnt)),
        "sw_ret": adopt_diff_cnt / float(max(1, diff_cnt)) * 100.0,
        "cov": cov_hit / float(max(1, cov_tot)) if cov_tot > 0 else 1.0,
        "l1_stale": l1_stale_sum / float(max(1, l1_cnt)),
        "l1_pred": l1_pred_sum / float(max(1, l1_cnt)),
    }


def fanout(jobs, n_workers=8):
    chunks = [jobs[i::n_workers] for i in range(n_workers)]
    procs = []
    for ch in chunks:
        if not ch:
            continue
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


def summarize_methods(rows, methods, std_name="GOSC_Std"):
    by_m = {m: sorted([r for r in rows if r["mode"] == m], key=lambda x: x["seed"]) for m in methods}
    std_T = np.array([r["T"] for r in by_m[std_name]], dtype=float)
    std_sym = float(np.mean([r["symbols"] for r in by_m[std_name]]))
    std_dup = float(np.mean([r["dup"] for r in by_m[std_name]]))
    out = {}
    for m in methods:
        rs = by_m[m]
        T = np.array([r["T"] for r in rs], dtype=float)
        diff = T - std_T
        ci = 1.96 * diff.std(ddof=1) / math.sqrt(len(diff)) if len(diff) > 1 else 0.0
        pv = paired_t_pvalue(diff) if m != std_name else 1.0
        wins = int(np.sum(diff < 0)); ties = int(np.sum(diff == 0)); losses = int(np.sum(diff > 0))
        sym = float(np.mean([r["symbols"] for r in rs]))
        dup = float(np.mean([r["dup"] for r in rs]))
        out[m] = {
            "mean_T": float(T.mean()), "delta_T": float(diff.mean()), "ci95": float(ci), "p_raw": float(pv),
            "wins": wins, "ties": ties, "losses": losses,
            "mean_symbols": sym, "delta_symbols_pct": (sym - std_sym) / max(1e-9, std_sym) * 100.0,
            "mean_dup": dup, "delta_dup_pct": (dup - std_dup) / max(1e-9, std_dup) * 100.0,
            "saved_pct": float(np.mean([r["saved"] for r in rs])) * 100.0,
            "test_harmful_risk": float(np.mean([r["risk"] for r in rs])),
            "adopt_rate_pct": float(np.mean([r["adopt"] for r in rs])) * 100.0,
            "sw_ret_pct": float(np.mean([r.get("sw_ret", 0.0) for r in rs])),
            "conformal_cov_pct": float(np.mean([r["cov"] for r in rs])) * 100.0,
            "l1_stale": float(np.mean([r["l1_stale"] for r in rs])),
            "l1_pred": float(np.mean([r["l1_pred"] for r in rs])),
        }
    return out


def calibrate_v5(task, dl, ls, cal_mode, cal_seeds, n_workers=8):
    cals = fanout([(task, dl, ls, "none", s, cal_mode, None, 0.0) for s in cal_seeds], n_workers=n_workers)
    bins = {b: [x for c in cals for x in c["res_bins"][str(b)]] for b in range(4)}
    q_rad = calibrate_conformal_radii(bins, alpha_cov=0.10)
    lam_hat, cal_risk = calibrate_seed_level_crc([c["cal_trace"] for c in cals], alpha=0.05, grid_steps=201)
    return q_rad, float(lam_hat), float(cal_risk)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        payload = json.loads(sys.stdin.read())
        sys.stdout.write(json.dumps([run_v5_locked_ep(tuple(j)) for j in payload]))
        sys.exit(0)

    if "--parity-check" in sys.argv:
        # 1) Check DEV seed 6900 parity against J1 / AdaptF
        r_s = run_v5_locked_ep(("search", 15, 0.5, "none", 6900, "V5_Ours_Full_CRC", {0: 5.0, 1: 10.0, 2: 14.0, 3: 24.0}, 0.535))
        r_r = run_v5_locked_ep(("rescue", 10, 0.0, "none", 6900, "V5_Ours_Full_CRC", {0: 5.0, 1: 10.0, 2: 14.0, 3: 24.0}, 0.600))
        # 2) Check GOSC_Std bit-exact parity on A1[0] (search d=5 l=0.0, seeds 9000..9159) vs v4_frozen_final_a1.json
        v4_a1 = json.loads((V4 / "v4_frozen_final_a1.json").read_text())
        gosc_rows = fanout([("search", 5, 0.0, "none", s, "GOSC_Std", None, 0.0) for s in range(9000, 9160)], n_workers=8)
        m_std = float(np.mean([r["T"] for r in gosc_rows]))
        v4_std = float(v4_a1[0]["methods"]["GOSC_Std"]["mean_T"])
        print(f"DEV6900 search d=15: T={r_s['T']} risk={r_s['risk']:.4f} | rescue d=10: T={r_r['T']} risk={r_r['risk']:.4f}")
        print(f"GOSC_Std A1[0] parity: ours={m_std:.6f} vs v4_frozen={v4_std:.6f} (diff={abs(m_std - v4_std):.2e})")
        assert abs(m_std - v4_std) < 1e-6, "GOSC_Std mismatch!"
        print("PARITY CHECK PASSED!")
        sys.exit(0)

    t0 = time.perf_counter()
    CAL_SEEDS = list(range(8000, 8150))       # 150 independent calibration seeds
    TEST_A1_SEEDS = list(range(9000, 9160))   # 160 untouched locked A-1 test seeds
    TEST_A2_SEEDS = list(range(9200, 9300))   # 100 untouched locked A-2 attack test seeds

    v4_a1_lookup = {
        (sc["task"], sc["dl_delay"], sc["dl_loss"]): sc
        for sc in json.loads((V4 / "v4_frozen_final_a1.json").read_text(encoding="utf-8"))
    }
    v4_a2_lookup = {
        (sc["task"], sc["attack"]): sc
        for sc in json.loads((V4 / "v4_frozen_final_a2.json").read_text(encoding="utf-8"))
    }

    SCENARIOS_A1 = [(task, dl, ls) for task in ("search", "rescue") for dl in (5, 10, 15) for ls in (0.0, 0.5)]
    ATTACKS_A2 = [(task, atk) for task in ("search", "rescue") for atk in ("replay", "tamper35", "selective20", "burst_blackout")]

    RERUN.mkdir(parents=True, exist_ok=True)
    a1_path = RERUN / "v5_frozen_final_a1.json"
    a2_path = RERUN / "v5_frozen_final_a2.json"

    a1_out = []
    benign_d10_cal = {}

    print("=== V5 FROZEN FINAL PHASE A-1: 150 CAL (8000..8149) + 160 LOCKED TEST (9000..9159) ===", flush=True)
    for task, dl, ls in SCENARIOS_A1:
        ts = time.perf_counter()
        q_rad, lam_hat, cal_risk = calibrate_v5(task, dl, ls, "V5_CAL", CAL_SEEDS, n_workers=8)
        q_ns, lam_ns, cal_r_ns = calibrate_v5(task, dl, ls, "V5_CAL_NoSweep", CAL_SEEDS, n_workers=8)
        if dl == 10 and ls == 0.0:
            benign_d10_cal[task] = (q_rad, lam_hat)

        live_methods = ["GOSC_Std", "V5_NoSweep_CRC", "V5_NoGate", "V5_Ours_Full_CRC"]
        jobs = []
        jobs += [(task, dl, ls, "none", s, "GOSC_Std", None, 0.0) for s in TEST_A1_SEEDS]
        jobs += [(task, dl, ls, "none", s, "V5_NoSweep_CRC", q_ns, lam_ns) for s in TEST_A1_SEEDS]
        jobs += [(task, dl, ls, "none", s, "V5_NoGate", q_rad, 0.0) for s in TEST_A1_SEEDS]
        jobs += [(task, dl, ls, "none", s, "V5_Ours_Full_CRC", q_rad, lam_hat) for s in TEST_A1_SEEDS]

        extra_cal = {}
        if task == "search" and dl >= 15:
            q_na, lam_na, cal_r_na = calibrate_v5(task, dl, ls, "V5_CAL_NoAdaptSW", CAL_SEEDS, n_workers=8)
            live_methods.append("V5_NoAdaptSW_CRC")
            jobs += [(task, dl, ls, "none", s, "V5_NoAdaptSW_CRC", q_na, lam_na) for s in TEST_A1_SEEDS]
            extra_cal["NoAdaptSW"] = {"lam_hat": lam_na, "cal_emp_risk": cal_r_na}

        rows = fanout(jobs, n_workers=8)
        summ = summarize_methods(rows, live_methods)

        v4_sc = v4_a1_lookup[(task, dl, ls)]
        assert abs(summ["GOSC_Std"]["mean_T"] - v4_sc["methods"]["GOSC_Std"]["mean_T"]) < 1e-6, "A1 GOSC_Std mismatch!"
        for ext_m in ("V4_Ours_Full_CRC", "V3_Ours_CRC", "Sender_DR", "CV_Always", "CoDe_Inspired", "Naive_Unguarded", "Oracle_TM"):
            if ext_m in v4_sc["methods"]:
                summ[ext_m] = v4_sc["methods"][ext_m]

        a1_out.append({
            "task": task, "dl_delay": dl, "dl_loss": ls,
            "q_radii_90": q_rad, "lam_hat": lam_hat, "cal_emp_risk": cal_risk,
            "nosweep_lam_hat": lam_ns, "nosweep_cal_risk": cal_r_ns,
            "extra_cal": extra_cal,
            "methods": summ,
        })
        d5 = summ["V5_Ours_Full_CRC"]
        d4 = summ["V4_Ours_Full_CRC"]
        dn = summ["V5_NoGate"]
        ds = summ["V5_NoSweep_CRC"]
        na_str = f" | NoAdSW={summ['V5_NoAdaptSW_CRC']['delta_T']:+5.2f}" if "V5_NoAdaptSW_CRC" in summ else ""
        print(
            f"  [{task.upper():6s} d={dl:2d} l={ls:.1f}] ({time.perf_counter()-ts:5.1f}s) lam={lam_hat:.3f} | "
            f"V4={d4['delta_T']:+6.2f} | NoSw={ds['delta_T']:+6.2f} | NoGate={dn['delta_T']:+6.2f}(r={dn['test_harmful_risk']:.3f}) | "
            f"V5_CRC={d5['delta_T']:+6.2f}±{d5['ci95']:4.2f}(p={d5['p_raw']:.4f}) r={d5['test_harmful_risk']:.4f} "
            f"cov={d5['conformal_cov_pct']:.1f}% adp={d5['adopt_rate_pct']:.1f}%{na_str}",
            flush=True,
        )
        a1_path.write_text(json.dumps(a1_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Holm-Bonferroni across all 12 A-1 benign conditions for V5_Ours_Full_CRC (and V5_NoSweep_CRC)
    for m_key in ("V5_Ours_Full_CRC", "V5_NoSweep_CRC"):
        p_raws = [sc["methods"][m_key]["p_raw"] for sc in a1_out]
        for sc, ph in zip(a1_out, holm_bonferroni(p_raws)):
            sc["methods"][m_key]["p_holm"] = ph
    a1_path.write_text(json.dumps(a1_out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== A-1 12-CONDITION SUMMARY (160 LOCKED SEEDS) ===", flush=True)
    for m_key in ("V4_Ours_Full_CRC", "V3_Ours_CRC", "V5_NoSweep_CRC", "V5_NoGate", "V5_Ours_Full_CRC", "Oracle_TM"):
        vals = [sc["methods"][m_key] for sc in a1_out if m_key in sc["methods"]]
        mdT = float(np.mean([v["delta_T"] for v in vals]))
        fa = sum(1 for v in vals if v["delta_T"] < 0)
        sig_raw = sum(1 for v in vals if v["delta_T"] < 0 and v["p_raw"] < 0.05)
        sig_h = sum(1 for v in vals if v["delta_T"] < 0 and v.get("p_holm", 1.0) < 0.05)
        mr = float(np.mean([v["test_harmful_risk"] for v in vals]))
        pr = sum(1 for v in vals if v["test_harmful_risk"] <= 0.05)
        pc = sum(1 for v in vals if v["conformal_cov_pct"] >= 90.0)
        print(f"  {m_key:18s}: mean_dT={mdT:+6.2f} | faster={fa:2d}/12 | p<.05:{sig_raw:2d}/12 (Holm:{sig_h:2d}/12) | risk={mr:.4f} ({pr:2d}/12<=5%) | cov>=90%:{pc:2d}/12", flush=True)

    print("\n=== V5 FROZEN FINAL PHASE A-2: 100 LOCKED ATTACK SEEDS (9200..9299) ZERO RE-CALIBRATION ===", flush=True)
    a2_out = []
    A2_LIVE = ["GOSC_Std", "V5_No_AntiReplay", "V5_No_ConsistencyCheck", "V5_NoGate", "V5_Ours_Full_CRC"]
    for task, atk in ATTACKS_A2:
        ts = time.perf_counter()
        q_rad, lam_hat = benign_d10_cal[task]
        base_ls = 0.2 if atk == "replay" else 0.0
        jobs = []
        for m in A2_LIVE:
            qr = None if m == "GOSC_Std" else q_rad
            lm = 0.0 if m in ("GOSC_Std", "V5_NoGate") else lam_hat
            jobs += [(task, 10, base_ls, atk, s, m, qr, lm) for s in TEST_A2_SEEDS]
        rows = fanout(jobs, n_workers=8)
        summ = summarize_methods(rows, A2_LIVE)

        v4_sc = v4_a2_lookup[(task, atk)]
        assert abs(summ["GOSC_Std"]["mean_T"] - v4_sc["methods"]["GOSC_Std"]["mean_T"]) < 1e-6, "A2 GOSC_Std mismatch!"
        for ext_m in ("V4_Ours_Full_CRC", "V3_Ours_CRC", "Oracle_TM"):
            if ext_m in v4_sc["methods"]:
                summ[ext_m] = v4_sc["methods"][ext_m]

        a2_out.append({
            "task": task, "attack": atk, "q_radii_90": q_rad, "lam_hat": lam_hat, "methods": summ
        })
        d5 = summ["V5_Ours_Full_CRC"]
        d4 = summ["V4_Ours_Full_CRC"]
        print(
            f"  [{task.upper():6s} {atk:14s}] ({time.perf_counter()-ts:5.1f}s) "
            f"V4={d4['delta_T']:+6.2f}(r={d4['test_harmful_risk']:.4f}) | "
            f"V5_CRC={d5['delta_T']:+6.2f}±{d5['ci95']:4.2f}(p={d5['p_raw']:.4f}) r={d5['test_harmful_risk']:.4f} cov={d5['conformal_cov_pct']:.1f}% | "
            f"NoAR={summ['V5_No_AntiReplay']['delta_T']:+6.2f} | NoCons={summ['V5_No_ConsistencyCheck']['delta_T']:+6.2f} | "
            f"NoGate={summ['V5_NoGate']['delta_T']:+6.2f}(r={summ['V5_NoGate']['test_harmful_risk']:.3f})",
            flush=True,
        )
        a2_path.write_text(json.dumps(a2_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Holm-Bonferroni across all 8 A-2 attack conditions
    p_raws = [sc["methods"]["V5_Ours_Full_CRC"]["p_raw"] for sc in a2_out]
    for sc, ph in zip(a2_out, holm_bonferroni(p_raws)):
        sc["methods"]["V5_Ours_Full_CRC"]["p_holm"] = ph
    a2_path.write_text(json.dumps(a2_out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== A-2 8-ATTACK SUMMARY (100 LOCKED SEEDS, ZERO RE-CALIBRATION) ===", flush=True)
    for m_key in ("V4_Ours_Full_CRC", "V3_Ours_CRC", "V5_No_AntiReplay", "V5_No_ConsistencyCheck", "V5_NoGate", "V5_Ours_Full_CRC", "Oracle_TM"):
        vals = [sc["methods"][m_key] for sc in a2_out if m_key in sc["methods"]]
        mdT = float(np.mean([v["delta_T"] for v in vals]))
        fa = sum(1 for v in vals if v["delta_T"] < 0)
        sig_raw = sum(1 for v in vals if v["delta_T"] < 0 and v["p_raw"] < 0.05)
        sig_h = sum(1 for v in vals if v["delta_T"] < 0 and v.get("p_holm", 1.0) < 0.05)
        mr = float(np.mean([v["test_harmful_risk"] for v in vals]))
        pr = sum(1 for v in vals if v["test_harmful_risk"] <= 0.05)
        pc = sum(1 for v in vals if v["conformal_cov_pct"] >= 90.0)
        print(f"  {m_key:22s}: mean_dT={mdT:+6.2f} | faster={fa}/8 | p<.05:{sig_raw}/8 (Holm:{sig_h}/8) | risk={mr:.4f} ({pr}/8<=5%) | cov>=90%:{pc}/8", flush=True)

    print(f"\n=== V5 LOCKED PHASE A COMPLETE in {time.perf_counter()-t0:.1f}s! ===", flush=True)
