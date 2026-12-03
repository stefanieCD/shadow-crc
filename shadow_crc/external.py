"""Components that were not part of the released source archive.

``run_v4_ep`` (discrete GOSC standard and V4 episodes), ``calibrate_aoi_shift_wcrc``,
and the audited MLX client (``LocalMLXServer``, ``EpClient``, and the non-V5 LLM
episode wrappers) are named here so the original V5 drivers still import. Calling
them raises ``MissingComponentError``. This module does not invent a simulator,
a calibrator, or a model server.

``make_pts_with_radii`` is implemented. It is the discrete counterpart of
``gosc.simulator.teammate_points`` plus the age-stratified conformal radius, matching
the continuous mate-point construction ``(x, y, r_j)`` in ``env2_continuous_coop``.
"""
from __future__ import annotations


class MissingComponentError(RuntimeError):
    """Raised when a path depends on a helper that was not in the source archive."""


def _missing(name: str):
    raise MissingComponentError(
        f"{name} is not included in this reproduction package. "
        "The discrete GOSC/V4 episode runner, the AoI-shift weighted CRC calibrator, "
        "and the audited local MLX client (server, episode client, and non-V5 LLM "
        "episode wrappers) were not part of the released sources. "
        "Locked Tables II-VI and Figures 1-5 are rebuilt from results/*.json and do not "
        "call this path. V5 episode bodies are unchanged and reach this error only when "
        "one of those missing paths actually executes."
    )


def run_v4_ep(*args, **kwargs):
    _missing("run_v4_ep")


def calibrate_aoi_shift_wcrc(*args, **kwargs):
    _missing("calibrate_aoi_shift_wcrc")


class LocalMLXServer:
    def __init__(self, *args, **kwargs):
        _missing("LocalMLXServer")

    def __enter__(self):
        _missing("LocalMLXServer")

    def __exit__(self, exc_type, exc, tb):
        return False


class EpClient:
    def __init__(self, *args, **kwargs):
        _missing("EpClient")


class LocalAuditedMLXBackend:
    def __init__(self, *args, **kwargs):
        _missing("LocalAuditedMLXBackend")


class V4LLMAgent:
    def __init__(self, *args, **kwargs):
        _missing("V4LLMAgent")


def run_v4_llm_ep(*args, **kwargs):
    _missing("run_v4_llm_ep")


def run_cont_llm_ep(*args, **kwargs):
    _missing("run_cont_llm_ep")


def pick_continuous_candidates(*args, **kwargs):
    _missing("pick_continuous_candidates")


def build_cont_llm_prompt(*args, **kwargs):
    _missing("build_cont_llm_prompt")


def summarize_block(*args, **kwargs):
    _missing("summarize_block")


def make_pts_with_radii(cfg, team_pos, team_intent, k, ages, q_radii):
    """Mate points ``(x, y, radius)`` for the discrete conformal lower bound.

    Selection matches ``teammate_points``: for every teammate ``j``, a higher-priority
    agent (``j < k``) contributes its intent cell when that intent is known, and
    otherwise the last known position. The radius is ``conformal_reachable_radius``
    for that teammate's age (0 when the age is 0), which is the grid counterpart of
    the continuous ``mates_pred_r`` triple ``(intent_or_predicted_xy, r_j)``.
    """
    from shadow_crc.v4_core import conformal_reachable_radius

    n = cfg.grid
    points = []
    for j in range(cfg.n_agents):
        if j == k:
            continue
        age = int(ages.get(j, 0)) if ages is not None else 0
        radius = conformal_reachable_radius(age, q_radii) if q_radii else 0
        if j < k and team_intent is not None and j in team_intent:
            x, y = divmod(int(team_intent[j]), n)
            points.append((x, y, radius))
        elif team_pos is not None and j in team_pos:
            x, y = team_pos[j]
            points.append((x, y, radius))
    return points
