# -*- coding: utf-8 -*-
"""
V5 Phase B: Multi-Model Local Apple Silicon MLX Frozen-LLM Closed-Loop Benchmark
(Discrete GOSC — 4/6 Majority Frozen-LLM Heterogeneous Teams)

Evaluates 5 methods side-by-side on strictly untouched locked seeds:
  - GOSC_Original       : Upstream GOSC prompt with delayed/stale view
  - Concise_1Line_Concat: Fair 1-line compact prediction appended to prompt
  - Ours_V4_Compact     : Previous V4 M1+M2+M3 + In-Place Compact Slot Interface
  - Ours_V5_Compact     : FROZEN V5 (Closed-Loop Shadow Rollout + Bayesian En-Route LLR
                          Suppression + Downside-Protected CRC psi_v5 + In-Place Compact Slot
                          Interface at ~0% token overhead + Full-Task Rescue Deconfliction)
  - LLM_Oracle_TM       : Zero-delay true teammate ceiling on the exact same 4/6 LLM team

Calibrated parameters (q_rad, lam_hat) are loaded DIRECTLY from locked `v5_frozen_final_a1.json`
and `v4_frozen_final_a1.json` — ZERO re-tuning on LLM seeds!
"""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import concurrent.futures, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import shadow_crc  # noqa: F401
V4 = ROOT / "results" / "baselines_v4"
RERUN = ROOT / "results" / "rerun"
LOCKED = ROOT / "results"

from gosc import Config, Simulation, llm_agent
from gosc.belief import Obs, sigmoid
from gosc.simulator import View, teammate_points
from gosc.rescue import rescue_choice
from shadow_crc.external import (
    LocalMLXServer, V4LLMAgent, EpClient, LocalAuditedMLXBackend, run_v4_llm_ep,
    make_pts_with_radii, summarize_block,
)
from shadow_crc.v4_core import (
    grid_utility, conformal_lower_bound_utility, select_with_hysteresis,
    joint_rescue_deconflict_v4,
)
from shadow_crc.v5_core import V5ShadowEngine, compute_decision_confidence_v5, pick_v5_sweep
from shadow_crc.model_paths import PUBLIC_MLX_IDS, parse_model_path_args, resolve_model_dir


def run_v5_llm_ep(model_tag, task, dl, ls, attack, seed, mode, q_rad, crc_lam, backend):
    if mode != "Ours_V5_Compact":
        return run_v4_llm_ep(model_tag, task, dl, ls, attack, seed, mode, q_rad, crc_lam, backend)

    LLM_IDS = (0, 1, 2, 3)
    cfg = Config().with_(
        task=task, grid=32, n_agents=6, n_victims=8, max_steps=260,
        dl_delay=dl, dl_loss=ls, llm_agents=LLM_IDS, llm_replan_every=15
    )
    key = f"v5b_{model_tag}_{task}_d{dl}_l{int(ls*10)}_{attack}_{mode}_s{seed}"
    ep_client = EpClient(backend)
    llm_agent._CLIENTS[key] = ep_client
    sim = Simulation(cfg.with_(llm_model=key), "gosc", seed)
    n = cfg.grid
    atk_rng = np.random.default_rng([seed, 777])

    sw_str, sw_cap = pick_v5_sweep(task, dl)
    pos_ts = {k: 0 for k in range(cfg.n_agents)}
    int_ts = {k: 0 for k in range(cfg.n_agents)}
    hist_snaps = []
    replayed_state = {}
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
    q_use = {int(k): float(v) for k, v in q_rad.items()}

    sim._start()
    for t in range(cfg.max_steps):
        sim.t = t
        if not sim.ideal_dl:
            sim.views = [View(sim, sim.snaps[sim.view_t[a.idx]]) for a in sim.agents]

        recs = []
        for a in sim.agents:
            det = sim.world.sense(a.pos, sim.sensor, sim.sense_rng)
            rec = Obs(t, a.idx, a.pos, det)
            sim.sensor.apply(a.pending_llr, rec)
            recs.append(rec)
        for a in sim.agents:
            vw = sim.view(a); L = sim.local_llr(a).reshape(-1)
            for cell in np.flatnonzero((L >= sim.thr) & ~vw.declared):
                cell = int(cell)
                if cell not in a.confirmed_pending:
                    a.confirmed_pending.add(cell)
                    sim.first_confirm.setdefault(cell, t)
                    sim.scheme.on_confirm(a, cell, t)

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
                hysteresis_peel=True, sweep_strength=sw_str, sweep_cap=sw_cap, sweep_from_st=True
            )

            L_raw = sim.local_llr(a)
            p_raw = sigmoid(L_raw).reshape(-1)
            p_raw[vw.declared] = 0.0
            if a.confirmed_pending: p_raw[list(a.confirmed_pending)] = 0.0
            p_grid = p_raw.reshape(n, n)

            p_eff = sigmoid(L_raw + L_dneg).reshape(-1)
            p_eff[vw.declared] = 0.0
            if a.confirmed_pending: p_eff[list(a.confirmed_pending)] = 0.0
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
            adopt = (psi >= crc_lam)

            if getattr(a, "kind", "") == "llm":
                use_cand_p = p_eff_grid if adopt else p_grid
                use_mate_p = pp if adopt else eff_pos
                use_int = pint if adopt else sint
                a.plan_v4(use_cand_p, p_grid, sim.plan_rng, "inplace_compact", vw, use_mate_p, use_int, ages)
            else:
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

    r = sim.result()
    nc = len(ep_client.trace)
    nv = sum(x["valid"] for x in ep_client.trace)
    ptoks = sum(x["prompt_tokens"] for x in ep_client.trace)
    ttoks = sum(x["total_tokens"] for x in ep_client.trace)
    out = {
        "model": model_tag, "task": task, "dl_delay": dl, "dl_loss": ls, "attack": attack,
        "mode": mode, "seed": seed,
        "T": int(r["completion_time"]),
        "saved": float(r.get("saved_fraction", 1.0 if r["completed"] else 0.0)),
        "symbols": int(r["symbols"]), "dup": int(dup),
        "calls": nc, "valid_calls": nv,
        "prompt_tok_per_call": ptoks / nc if nc else 0.0,
        "total_tokens": ttoks,
    }
    print(f"  [DONE] {key:60s} | T={out['T']:3d} | dup={out['dup']:3d} | prm/call={out['prompt_tok_per_call']:5.1f} | {nv}/{nc} ok", flush=True)
    return out


def load_cal_map(json_path):
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    out = {}
    for sc in data:
        key = (sc["task"], int(sc["dl_delay"]), float(sc["dl_loss"]))
        out[key] = ({int(k): float(v) for k, v in sc["q_radii_90"].items()}, float(sc["lam_hat"]))
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    llm_agent.LLMAgent = V4LLMAgent

    v5_cal = load_cal_map(LOCKED / "v5_frozen_final_a1.json")
    v4_cal = load_cal_map(V4 / "v4_frozen_final_a1.json")

    MODES = ["GOSC_Original", "Concise_1Line_Concat", "Ours_V4_Compact", "Ours_V5_Compact", "LLM_Oracle_TM"]

    catalog = [
        ("qwen3_4b", 4,
         [("rescue", 15, 0.5, "none", list(range(9500, 9516))),
          ("rescue", 10, 0.2, "replay", list(range(9550, 9566)))]),
        ("llama31_8b", 4,
         [("rescue", 15, 0.5, "none", list(range(9500, 9516))),
          ("rescue", 10, 0.2, "replay", list(range(9550, 9566)))]),
        ("phi4_14b", 2,
         [("rescue", 15, 0.5, "none", list(range(9500, 9508)))]),
    ]
    cli_paths = parse_model_path_args(sys.argv)
    runnable = []
    for m_tag, conc, runs in catalog:
        snap = resolve_model_dir(m_tag, cli_paths)
        if snap is None:
            print(
                f"[SKIP] {m_tag}: no local weight directory. Public id {PUBLIC_MLX_IDS[m_tag]}. "
                f"Pass --model-path {m_tag}=DIR or set the matching SHADOW_CRC_MODEL_* variable.",
                flush=True,
            )
            continue
        runnable.append((m_tag, snap, conc, runs))
    if not runnable:
        print("[SKIP] No local MLX weight directories. Phase B was not executed.", flush=True)
        sys.exit(0)

    RERUN.mkdir(parents=True, exist_ok=True)
    out_path = RERUN / "v5_phase_b_local_mlx.json"
    summaries, raw_rows = [], []

    for m_tag, snap, conc, runs in runnable:
        print(f"\n================ V5 PHASE B LOCAL MLX [{m_tag}] ================", flush=True)
        with LocalMLXServer(str(snap), decode_concurrency=conc, prompt_concurrency=conc, prompt_cache_size=0,
                            log_path=RERUN / f"v5_{m_tag}.server.log") as server:
            backend = LocalAuditedMLXBackend(server, m_tag, snap)
            for task, dl, ls, atk, seeds in runs:
                cal_ls = 0.0 if atk != "none" else ls
                q5, lam5 = v5_cal[(task, dl, cal_ls)]
                q4, lam4 = v4_cal[(task, dl, cal_ls)]
                setting = f"{task.upper()} d={dl} l={ls:.1f} atk={atk}"
                print(f"\n=== [{m_tag}] {setting} | n={len(seeds)} LOCKED SEEDS | V5 lam={lam5:.3f} V4 lam={lam4:.3f} ===", flush=True)
                jobs = []
                for s in seeds:
                    for m in MODES:
                        if m == "Ours_V5_Compact":
                            jobs.append((task, dl, ls, atk, s, m, q5, lam5))
                        else:
                            jobs.append((task, dl, ls, atk, s, m, q4, lam4))
                sub = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                    futs = [pool.submit(run_v5_llm_ep, m_tag, t, d, l, a, s, m, qr, lm, backend)
                            for (t, d, l, a, s, m, qr, lm) in jobs]
                    for f in concurrent.futures.as_completed(futs):
                        res = f.result()
                        sub.append(res); raw_rows.append(res)
                summaries.append(summarize_block(m_tag, setting, seeds, MODES, sub))
                out_path.write_text(
                    json.dumps({"summaries": summaries, "raw": raw_rows}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    print(f"\n=== V5 PHASE B LOCAL MLX COMPLETE in {time.perf_counter()-t0:.1f}s! ===", flush=True)
