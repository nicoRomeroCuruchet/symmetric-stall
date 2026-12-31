"""Every number the Case II text quotes, read back from one results directory.

The manuscript's results section carries about eighty figures in prose. They
come from a dozen JSON files, and each time the model changes they have to be
found again. This prints them, labelled by the sentence they belong to, so a
re-run of the suite under another model is followed by reading one listing
instead of hunting through logs.

It computes nothing new: every value is read from an artefact the suite
already wrote. A file that is missing is reported and skipped, so the listing
can be produced while the suite is still running.

    python scripts/paper1/paper_numbers.py results/6_riley_engine
    python scripts/paper1/paper_numbers.py results/7_cm_newsom
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

CANON = "a20_v0.85"
NOMINAL_CELL = "m1.000_dx+0.000"


def load(d: Path, name: str):
    p = d / name
    if not p.exists():
        print(f"\n[missing] {name}")
        return None
    return json.loads(p.read_text())


def head(title: str) -> None:
    print(f"\n=== {title}")


def rng(x) -> str:
    x = np.asarray(x, dtype=float)
    return f"{x.min():.2f} .. {x.max():.2f}"


def procedures(d: Path) -> None:
    r = load(d, "procedures.json")
    if r is None:
        return
    head("procedures.json  (pilot-error axes, policy structure)")
    print("run_config:", r.get("run_config"))
    ev = r["caa_evidence"]
    print(f"full-throttle argmax: {100 * ev['full_throttle_frac_global']:.1f}% "
          f"of the grid, {100 * ev['full_throttle_frac_window']:.1f}% in the "
          f"recovery window")
    h0 = r["optimal_canonical"]["h"]
    print(f"optimum at the canonical entry: {h0:.2f} m; "
          f"elevator switch t* = {r['optimal_switch_time_s']:.2f} s")

    e1 = r["e1_power_delay"]["instant"]
    taus = sorted(e1, key=float)
    print("late power (instant application after tau), cost over tau = 0:")
    for tau in taus:
        if float(tau) == 0.0:
            continue
        cost = [e1["0"][k]["h"] - e1[tau][k]["h"] for k in e1[tau]]
        can = e1["0"][CANON]["h"] - e1[tau][CANON]["h"]
        print(f"  tau = {float(tau):4.2f} s: canonical {can:6.2f} m, nine "
              f"entries {rng(cost)} m  ({can / float(tau):.1f} m/s)")

    e3b = r["e3b_switch_delay"]
    print("late pull (nose-down held tau_s past the switch):")
    for tau in sorted(e3b, key=float):
        h = np.array([e3b[tau][k]["h"] for k in e3b[tau]])
        base = np.array([e3b["0"][k]["h"] for k in e3b[tau]])
        can = e3b[tau][CANON]["h"]
        print(f"  tau_s = {float(tau):4.2f} s: canonical {can:7.2f} m "
              f"(x{can / e3b['0'][CANON]['h']:.2f}), nine entries "
              f"{rng(h)} m, cost over tau_s = 0 {rng(base - h)} m")

    print("timid pull (ceiling on the deflection, still flown on alpha):")
    for cap, v in sorted(r["e3c_partial_pull"].items(), key=lambda kv: float(kv[0])):
        v = v[CANON] if CANON in v else v
        print(f"  ceiling {float(cap):6.1f} deg: {v['h']:8.2f} m "
              f"({v['h'] - h0:+.2f} vs optimum) {v['status']}")

    print("held pull (deflection frozen, no feedback):")
    for de, v in sorted(r["e3d_held_pull"].items(), key=lambda kv: float(kv[0])):
        v = v[CANON] if CANON in v else v
        print(f"  held -{float(de):4.1f} deg: {v['h']:8.2f} m  "
              f"alpha_max {v.get('alpha_max_deg', float('nan')):5.1f} deg  "
              f"{v['status']}")


def time_domain(d: Path) -> None:
    r = load(d, "time_domain_audit.json")
    if r is None:
        return
    head("time_domain_audit.json  (the canonical trajectory)")
    arms = {a["arm"]: a for a in r["arms"]}
    for name, a in arms.items():
        print(f"  {name:18s} dh {a['h_m']:8.2f} m  t {a['t_s']:5.2f} s  "
              f"{a['status']:9s} t->alpha_s {a['t_reach_alpha_s']:.2f} s  "
              f"alpha_min {a['alpha_min_deg']:.2f}  mean alpha arc "
              f"{a['alpha_mean_arc_deg']:.2f}  mean de arc "
              f"{a['de_mean_arc_deg']:.2f}  de_min {a['de_min_deg']:.2f}  "
              f"engine 90% at {a['t_eff_90pct_s']:.2f} s")
    dp = arms["DP optimum"]
    caa, faa = arms["CAA (alpha-hold)"], arms["FAA (alpha-hold)"]
    print(f"  optimum over CAA {dp['h_m'] - caa['h_m']:.2f} m, over FAA "
          f"{dp['h_m'] - faa['h_m']:.2f} m, CAA over FAA "
          f"{caa['h_m'] - faa['h_m']:.2f} m")
    print(f"  pull authority of the optimum (cap of the scripted pilots): "
          f"{dp['de_min_deg']:.2f} deg")
    print(f"  FAA gating delay: "
          f"{faa['t_cmd_full_s'] - caa['t_cmd_full_s']:.2f} s")


def ideal_engine(d: Path) -> None:
    r = load(d / "ideal_engine", "maneuvers.json")
    if r is None:
        return
    head("ideal_engine/maneuvers.json  (same policy, instantaneous engine)")
    print("run_config:", r.get("run_config"))
    ref = r["optimal_ref"]
    v = ref[CANON] if CANON in ref else ref
    print(f"  optimum at the canonical entry, ideal engine: {v}")


def closed_loop_alpha(d: Path) -> None:
    r = load(d, "closed_loop_alpha.json")
    if r is None:
        return
    head("closed_loop_alpha.json  (where the flown recoveries reverse and ride)")
    e = r["entries"]
    ok = [x for x in e if x["status"] == "recovered"]
    print(f"  recovered {len(ok)}/{len(e)}; not recovered: "
          f"{[(x['alpha0_deg'], x['vnorm0']) for x in e if x['status'] != 'recovered']}")
    for key, label in (("reversal_alpha_deg", "reversal alpha"),
                       ("arrest_alpha_deg", "arrest alpha (mean)"),
                       ("final_alpha_deg", "alpha at level-off"),
                       ("reversal_q_degps", "q at reversal (deg/s)"),
                       ("reversal_gamma_deg", "gamma at reversal"),
                       ("reversal_t_s", "t at reversal (s)")):
        x = np.array([v[key] for v in ok if key in v])
        print(f"  {label:24s} median {np.median(x):6.2f}  p5 "
              f"{np.percentile(x, 5):6.2f}  p95 {np.percentile(x, 95):6.2f}  "
              f"min {x.min():6.2f}  max {x.max():6.2f}  (n = {len(x)})")


def montecarlo(d: Path) -> None:
    r = load(d, "ic_montecarlo_scripted.json")
    if r is None:
        return
    head("ic_montecarlo_scripted.json  (the Monte Carlo certificate)")
    arms = ("optimal", "caa_scripted", "faa_scripted")
    h = {k: np.array(r[k]["h"]) for k in arms}
    st = {k: np.array(r[k]["status"]) for k in arms}
    ok = np.all([st[k] == "recovered" for k in arms], axis=0)
    opt, caa, faa = (h[k][ok] for k in arms)
    adv = caa - faa
    print(f"  recovered under every arm: {ok.sum()}/{len(ok)}")
    print(f"  CAA beats FAA at {100 * np.mean(caa > faa):.1f}% of entries; "
          f"advantage median {np.median(adv):.2f} m, smallest {adv.min():.2f} m")
    for k, x in (("optimal", opt), ("caa_scripted", caa), ("faa_scripted", faa)):
        print(f"  {k:13s} median {np.median(x):7.2f}  p5 "
              f"{np.percentile(x, 5):7.2f}  excess over optimum: median "
              f"{np.median(opt - x):6.2f}  p95 {np.percentile(opt - x, 95):6.2f}")
    for i in np.where(~ok)[0]:
        pt = {k: round(v[i], 2) for k, v in r["points"].items()}
        print(f"  entry {i} not recovered by all: {pt} -> "
              f"{ {k: st[k][i] for k in arms} }")


def robustness(d: Path) -> None:
    r = load(d, "robustness.json")
    if r is None:
        return
    head("robustness.json  (nominal policy on the perturbed aircraft)")
    cells = r["cells"]
    n = sum(len(c) for c in cells.values())
    h_nom = cells[NOMINAL_CELL][CANON]["h"]
    print(f"  {len(cells)} cells x {len(next(iter(cells.values())))} entries "
          f"= {n} rollouts; nominal canonical {h_nom:.2f} m")
    for mf in (0.85, 1.15):
        print(f"  mass x{mf:.2f}, nominal CG: canonical "
              f"{cells[f'm{mf:.3f}_dx+0.000'][CANON]['h']:.2f} m")
    for dx in r["dxcg"]:
        c = cells[f"m1.000_dx{dx:+.3f}"][CANON]
        print(f"  CG {-100 * dx:+5.1f}% of chord (forward positive): excess "
              f"{h_nom - c['h']:+.2f} m ({c['status']})")
    a0 = {k: float(k.split("_")[0][1:]) for k in next(iter(cells.values()))}
    over = max(c[k]["alpha_max_deg"] - a0[k] for c in cells.values() for k in c)
    bad = [(ck, k, c[k]["status"]) for ck, c in cells.items() for k in c
           if c[k]["status"] != "recovered"]
    print(f"  alpha exceeds its entry value by at most {over:.2f} deg")
    print(f"  recovered {n - len(bad)}/{n}; not recovered: {bad}")
    canon_all = np.array([c[CANON]["h"] for c in cells.values()])
    print(f"  canonical entry across the matrix: {rng(canon_all)} m; excess "
          f"{rng(h_nom - canon_all)} m")

    s = load(d, "robustness_steady_state.json")
    if s is not None:
        for mf, v in s.items():
            print(f"  mass x{mf}: steady sink {v['sink_mps']:.2f} m/s, "
                  f"gamma_ss {v['gamma_ss_deg']:+.2f} deg, crossings of level "
                  f"in {v['horizon_s']:.0f} s: {v['gamma_crossings']}")


def retrain(d: Path) -> None:
    r = load(d / "retrain-mass", "retrain_mass_study.json")
    if r is None:
        return
    head("retrain-mass/retrain_mass_study.json  (retraining)")
    print("run_config:", r.get("run_config"))
    rows = r["rows"]
    cases = sorted({(x["mass_factor"], x["cg_aft_m"]) for x in rows},
                   key=lambda c: (c[1] != 0.0, c[0]))
    med_res = []
    for mf, cg in cases:
        sub = [x for x in rows if (x["mass_factor"], x["cg_aft_m"]) == (mf, cg)]
        floor = np.array([abs(x["h_pi_M1"]) for x in sub])
        raw_p = np.array([x["excess_raw_pct"] for x in sub])
        res_p = np.array([x["excess_rescaled_pct"] for x in sub])
        raw_m = np.array([x["excess_raw_m"] for x in sub])
        res_m = np.array([x["excess_rescaled_m"] for x in sub])
        med_res.append(float(np.median(res_m)))
        print(f"  m x{mf:.2f}, cg_aft {cg:+.5f} m: retrained loss "
              f"{floor.min():.1f}-{floor.max():.1f} m | raw {rng(raw_m)} m "
              f"({rng(raw_p)} %) | rescaled {rng(res_m)} m ({rng(res_p)} %), "
              f"median {np.median(res_m):+.2f} m, mean |.| "
              f"{np.mean(np.abs(res_m)):.2f} m")
    allf = np.array([abs(x["h_pi_M1"]) for x in rows])
    allr = np.array([x["excess_rescaled_m"] for x in rows])
    print(f"  all cases: retrained loss {allf.min():.1f}-{allf.max():.1f} m; "
          f"rescaled excess {rng(allr)} m; per-case medians "
          f"{[round(m, 2) for m in med_res]}; most negative cell "
          f"{allr.min():.2f} m")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    d = Path(sys.argv[1])
    print(f"numbers from {d}")
    for section in (procedures, time_domain, ideal_engine, closed_loop_alpha,
                    montecarlo, robustness, retrain):
        section(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
