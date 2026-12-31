"""The numbers the Case II text quotes that no other script writes down.

Four short checks, all at or around the canonical entry, each behind one
sentence of the manuscript:

  1. tau_e sensitivity. "Absolute losses inherit the uncertainty of tau_e,
     0.8 +/- 0.2 s, worth approximately +/- 2 m": the optimum flown at
     tau_e = 0.6, 0.8, 0.85 and 1.0 s.
  2. Greedy execution. "Evaluated greedily the policy overshoots in pitch
     and loses ... m more": the same policy read with the re-derived argmax
     instead of the barycentric action blend. The sentence used to say
     "several times the altitude", which was measured on an earlier model and
     is not true of this one: the two executions differ by about 2%. Slow,
     about half an hour: the argmax runs the plant over the whole action set
     at every step.
  3. Level crossings. "Genuine crossings arrive at ... deg/s": gamma-dot on
     the last step of every recovery of the 5 x 7 entry grid, which is what
     separates the two clauses of the stopping rule.
  4. Affinity of the blend. The plant is affine in the elevator except for
     the quadratic drag term, so the field of a blended action differs from
     the blend of the fields. Measured at the canonical entry for the widest
     mix there is, the two elevator stops, as a fraction of the field norm.

The policy and the model come from the run configuration, as everywhere else.

Output: text_checks.json in paths.out_dir(), and the same on stdout.

    PYTHONPATH=src THRUST_MODEL=riley ENGINE_TAU_S=0.85 \\
        STALL_POLICY=<npz> python scripts/paper1/paper_text_checks.py
"""
import json
import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

TAU_E = (0.6, 0.8, 0.85, 1.0)
ALPHA0_DEG = (16.0, 18.0, 20.0, 22.0, 25.0)
V0_NORM = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)


def main():
    os.environ.setdefault("THRUST_MODEL", "riley")
    from symmetric_stall import paths, runconfig
    from symmetric_stall.aircraft.symmetric_stall import SymmetricStall
    from symmetric_stall.procedures import CANONICAL, ctrl_optimal, rollout
    from symmetric_stall.utils.utils import get_optimal_action_greedy

    env = SymmetricStall()
    pi = paths.load_policy(env=env)
    a0, v0 = CANONICAL
    out = {"run_config": runconfig.describe(),
           "policy": paths.policy_path().name}

    # 1. engine time constant
    out["tau_e"] = {}
    for tau in TAU_E:
        r = rollout(env, pi, ctrl_optimal, a0, v0, engine_tau=tau)
        out["tau_e"][f"{tau:g}"] = {"h": float(r["h"]), "status": r["status"]}
        logger.info("tau_e = %.2f s: %.2f m (%s)", tau, r["h"], r["status"])
    ideal = rollout(env, pi, ctrl_optimal, a0, v0, engine_tau=0.0)
    out["tau_e"]["0"] = {"h": float(ideal["h"]), "status": ideal["status"]}
    logger.info("tau_e = 0 (ideal engine): %.2f m", ideal["h"])

    # 2. greedy execution against the blend, same engine
    blend = rollout(env, pi, ctrl_optimal, a0, v0, record=True)
    greedy = rollout(env, pi, ctrl_optimal, a0, v0, record=True,
                     policy_action=get_optimal_action_greedy)

    def excursion(r):
        """What the pitch does after the unstall: the overshoot, if any."""
        h = r["hist"]
        return {"alpha_min_deg": float(np.rad2deg(np.min(h["alpha"]))),
                "q_max_degps": float(np.rad2deg(np.max(h["q"]))),
                "de_sign_changes": int(np.sum(
                    np.diff(np.sign(h["de_cmd"])) != 0))}

    out["greedy"] = {"blend_h": float(blend["h"]),
                     "blend_t": float(blend["t"]),
                     "blend": excursion(blend),
                     "greedy_h": float(greedy["h"]),
                     "greedy_t": float(greedy["t"]),
                     "greedy_status": greedy["status"],
                     "greedy": excursion(greedy),
                     "ratio": float(greedy["h"] / blend["h"])}
    logger.info("blend %.2f m, greedy %.2f m (%s): x%.2f", blend["h"],
                greedy["h"], greedy["status"], greedy["h"] / blend["h"])
    logger.info("  blend  %s", out["greedy"]["blend"])
    logger.info("  greedy %s", out["greedy"]["greedy"])

    # 3. gamma-dot at the end of every recovery of the entry grid
    dt = env.airplane.TIME_STEP
    rates, converged = [], []
    for al in ALPHA0_DEG:
        for vn in V0_NORM:
            r = rollout(env, pi, ctrl_optimal, al, vn, record=True)
            if r["status"] != "recovered":
                continue
            g = np.rad2deg(np.asarray(r["hist"]["gamma"]))
            rate = float((g[-1] - g[-2]) / dt)
            # The last recorded gamma precedes the closing step. A recovery
            # that closes from below the tolerance did so by convergence.
            (rates if rate > 0.05 else converged).append(
                {"alpha0_deg": al, "vnorm0": vn, "gamma_dot_degps": rate})
    x = np.array([c["gamma_dot_degps"] for c in rates])
    out["crossings"] = {"n_crossing": len(rates), "n_converged": len(converged),
                        "gamma_dot_min": float(x.min()),
                        "gamma_dot_max": float(x.max()),
                        "converged": converged}
    logger.info("level crossings: %d cross at %.2f .. %.2f deg/s, %d converge "
                "%s", len(rates), x.min(), x.max(), len(converged),
                [(c["alpha0_deg"], c["vnorm0"],
                  round(c["gamma_dot_degps"], 4)) for c in converged])

    # 4. affinity of the elevator blend at the canonical entry
    plant = env.airplane
    state = (0.0, v0, np.deg2rad(a0), 0.0)
    lo, hi = np.deg2rad(-25.0), np.deg2rad(15.0)

    def field(de):
        return np.array(plant.derivatives(*state, de, 1.0), dtype=float)

    mean_field = 0.5 * (field(lo) + field(hi))
    gap = field(0.5 * (lo + hi)) - mean_field
    out["affinity"] = {
        "residual_pct": float(100 * np.linalg.norm(gap)
                              / np.linalg.norm(mean_field)),
        "gap": gap.tolist(), "mean_field": mean_field.tolist()}
    logger.info("blend of the two elevator stops at the canonical entry: "
                "field residual %.2f%% (all of it in V-dot: %s)",
                out["affinity"]["residual_pct"],
                np.array2string(gap, precision=5))

    (paths.out_dir() / "text_checks.json").write_text(json.dumps(out, indent=1))
    logger.info("[+] text_checks.json written")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
