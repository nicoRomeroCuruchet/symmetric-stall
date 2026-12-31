# Case II re-flown with a thrust-dependent static pitching moment

Everything in `6_riley_engine/` was computed on Riley's tables verbatim, and in
those tables the static pitching moment `Cm_o` does not depend on power: the
`C_T = 0` and `C_T = 0.5` columns of his Table III(c) are identical. This
directory is the whole Case II suite again under `CM_MODEL=newsom`, which adds
to the power-on column the increment measured by Newsom, Satran and Johnson
(NASA TP-2011, 1982), the wind-tunnel report Riley's model was built from.

The policy is re-solved for the new model (it is not the old policy flown on a
new plant), the engine lag is Riley's `tau_e = 0.85 s` in the evaluation, and
nothing else in the aircraft changed: lift, drag, damping, elevator
effectiveness and thrust are the tables of `6_riley_engine/`.

The Riley-only state of the repository and of the manuscript is the tag
`pre-cm-ct`.

## The model

    Cm_o(alpha, C_T = 0.5) = Cm_o(alpha, C_T = 0) + (0.5 / 0.1375) * dCm_N(alpha)

`dCm_N` is the power-on minus power-off difference digitised from Newsom's
Figs. 45(a) and 45(b) (elevator neutral, complete airplane), interpolated to
Riley's fourteen breakpoints. The digitised points and the resulting column
live in `scripts/verify/verificar_cm_newsom.py`, which regenerates the column
and checks the plant against it.

Three choices, in decreasing order of how well they are supported:

1. **Only the increment is taken.** The two reports disagree on the power-off
   moment (0.27 against 0.15 near -10 deg), so Newsom's absolute curve is not
   mixed into Riley's model.
2. **The tested power level is 0.1375 on Riley's scale.** Newsom tested one
   power setting, `C_T = 0.11`, and defines `C_T` as an *effective* thrust
   coefficient, `[Drag(prop off) - Drag(prop running)] / (q S)` (symbol list,
   report p. 3; the power setting is on p. 6). Riley's `C_T` is shaft thrust, and his drag table returns 80 %
   of it: `CD_o(0.5) - CD_o(0) = -0.80 * 0.5 * cos(alpha)` at all fourteen
   breakpoints to four decimals, the same factor as his Appendix B correction.
   Hence `0.11 / 0.80`. The lift data agree: Newsom's power increment in lift
   at 21, 26 and 32 deg averages 0.20, Riley's table scaled to 0.1375 gives
   0.18, scaled to 0.11 it gives 0.15 (read off Fig. 44; a consistency check,
   not a proof, since the two power-off lift curves differ).
3. **The increment is extrapolated linearly, by a factor 3.6.** Riley's tables
   are linear in `C_T` by construction (two columns), and he states that "the
   power-on test data were extrapolated so that the model would cover thrust
   coefficients up to 0.5" (p. 4). His own power-on columns are analytic in
   `C_T`: drag falls by `0.80 C_T cos(alpha)` and lift grows by
   `3.0 C_T sin(alpha)`. The recovery needs the extrapolation: full throttle
   gives `C_T = 0.42` at `0.85 V_s` and `0.50` at `0.785 V_s`.

**The weak point.** The factor 3.6 multiplies the scatter of the measured
difference too. Above 25 deg the extrapolated column is irregular (-0.65,
-0.56, -0.67, -0.56 at 25, 30, 35, 40 deg) where the measured difference is
-0.065, -0.023, -0.032, +0.013. That is noise amplified, not aerodynamics.
The entries the paper flies sit below it for most of each recovery, and the
deep entries were flown as a check (below), but the shape of that column above
25 deg should not be read as a result. Newsom's own text reads the tested
level as showing no effect: "neither power nor flap deflection had any
significant effect on the pitching moment" (p. 14).

`fig_riley_coeff_row.png` panel (b) shows the three levels: power off, the
tested level, and the extrapolation. `cm_newsom_measured_vs_model.png` shows
the digitised points beside the model.

## Verification

| check | result |
|---|---|
| Newsom column in the plant vs. the digitised data | match, 4.8e-05 |
| 27 kernel tables vs. the plant (laptop and RTX 4090) | match |
| CPU plant vs. CUDA kernel, one-step transitions | 2e-05 (tolerance 1e-4), also at mass 0.9 and mass 1.15 with the forward CG |
| interrupted and resumed solve vs. uninterrupted | identical policy and value function |
| paper's numbers reproduced from `6_riley_engine/` by `paper_numbers.py` | all of them |

Scripts: `scripts/verify/verificar_cm_newsom.py`, `verificar_tablas_kernel.py`,
`verificar_cpu_vs_kernel.py`.

## What changed in the results

Canonical entry (level, `alpha_0 = 20 deg`, `V_0 = 0.85 V_s`), `tau_e = 0.85 s`.

| quantity | Riley (`6_riley_engine`) | Riley + Newsom (here) |
|---|---|---|
| optimum | -19.79 m | **-20.48 m** |
| scripted CAA / FAA | -32.17 / -36.12 m | -32.64 / -36.54 m |
| optimum over CAA / FAA | 12.38 / 16.33 m | 12.16 / 16.06 m |
| same policy, ideal engine | -9.35 m | -10.06 m |
| elevator switch `t*` | 0.27 s | 0.26 s |
| mean alpha / mean elevator on the arc | 13.30 deg / -6.44 deg | 12.98 deg / -7.43 deg |
| pull authority of the optimum | -17.50 deg | -16.86 deg |
| full-throttle argmax, grid / recovery window | 99.0 % / 99.7 % | 99.0 % / 99.7 % |
| elevator reversal alpha, median (p5-p95) | 17.2 (15.0-20.6) | 17.5 (14.9-20.3) |
| arrest alpha, median (p5-p95) | 13.9 (13.8-14.0) | 13.5 (13.4-13.9) |
| alpha at level-off, median (p5-p95) | 14.0 (13.9-14.1) | 13.9 (13.8-14.1) |
| Monte Carlo: CAA beats FAA | 100.0 % of 999 | 100.0 % of 999 |
| Monte Carlo: median CAA-over-FAA, smallest | 4.83 m, 0.17 m | 4.79 m, 0.17 m |
| Monte Carlo: median excess of CAA / FAA over the optimum | 13.47 / 18.18 m | 12.65 / 17.20 m |
| robustness: mass -15 % / +15 %, nominal CG | -13.75 / -29.79 m | -14.38 / -29.97 m |
| robustness: CG 10 % forward / 15 % aft | +2.86 / -3.19 m | +2.87 / -3.29 m |
| robustness: recovered | 1635 of 1638 | **1638 of 1638** |
| steady descent at +10 % / +15 % mass | 0.27 / 0.67 m/s | 0.21 / 0.66 m/s |
| late power, 2 s (nine entries) | 20.7-21.7 m | 20.6-21.5 m |
| late pull, 0.5 s / 1 s (canonical) | x1.44 / x2.61 | x1.42 / x2.51 |
| late pull, 1 s, cost over the optimum (nine entries) | 26.8-35.0 m | 26.4-34.4 m |
| best frozen pull (the equivalent control) | -5 deg | **-7.5 deg** |
| frozen pull: no recovery within 15 s from | -12.5 deg | -17.5 deg |
| frozen pull at -25 deg / -2.5 deg | -97.8 / -33.3 m | -81.8 / -27.0 m |
| elevator lag 0.1 s, cost to the optimum | 0.29 m | 0.25 m |
| `tau_e` = 0.6 / 0.8 / 1.0 s | -17.0 / -19.3 / -21.3 m | -17.8 / -20.0 / -22.0 m |
| greedy execution instead of the blend | -20.16 m (x1.02) | -20.84 m (x1.02) |
| gamma-dot at the level crossing, 34 recoveries | 0.63-6.27 deg/s | 0.62-6.50 deg/s |
| non-affine residual of the elevator blend | 0.80 % | 0.40 % |

Reading it:

- **The conclusions hold.** Full power from the start, a switch on a surface in
  state space, optimum < CAA < FAA at every sampled entry. The optimum loses
  0.7 m more (3 %); the margins between arms move by 0.2 m.
- **The pull needs more up elevator.** Under power the stalled aircraft now
  pitches down harder, so the sliding arc averages -7.4 deg instead of -6.4,
  and the best frozen deflection moves from -5 to -7.5 deg. The two agree
  better than before.
- **The pull still ends on 14 deg**, but reaches it later, so its mean over the
  arrest drops from 13.9 to 13.5 deg. The manuscript's table gains a level-off
  row to say so.
- **The aft-CG corner recovers.** The three cells that timed out at +15 % mass
  with the CG at the aft data edge now close: the extra nose-down moment under
  power restores the pitch stiffness the aft CG removes.
- **A frozen full pull is less catastrophic**, for the same reason: the nose
  comes down harder, so the same deflection reaches a lower angle of attack.

Deep entries, where the irregular part of the column acts, were flown under
both models (`deep_entries/`, `V_0 = 0.80-0.90 V_s`): all 36 rollouts recover,
the optimum loses 0.6-0.8 m more, and the order optimum < CAA < FAA holds.

## Retraining

`retrain-mass/` needs the four re-solved policies (mass -10 %, mass +10 %, CG
10 % forward, CG forward with +15 % mass). Done on 2026-12-31. The nominal and
mass -10 % policies were solved on the lab 4090 (about 1 h 45 each); the lab
went offline, so the other three were solved on the udesa 3090 (4 to 5.5 h
each) from the same commit, `e882ef3`.

| | Riley Cm | Newsom Cm |
|---|---|---|
| raw excess, mass +10 % (max) | +14.1 % | +9.7 % |
| raw excess, CG fwd with +15 % mass (max) | +18.6 % | +13.1 % |
| rescaled excess, any cell (max) | +2.3 % | +1.7 % |
| CG case, largest departure from the floor | 0.3 % | 1.2 % |
| rescaled excess, range | -0.23 to +0.40 m | -0.21 to +0.28 m |
| retrained loss, all cases | 9.0 to 45.7 m | 9.5 to 46.5 m |

In the CG case all nine cells are negative (the nominal policy beats the
re-solved one by 0.02 to 0.21 m). The text reads this as evaluation noise.

## Files

Same names as `6_riley_engine/`, plus:

| file | what it is |
|---|---|
| `closed_loop_alpha.json` | one record per entry behind the closed-loop alpha table |
| `text_checks.json` | `tau_e` sensitivity, greedy execution, crossing rates, affinity residual |
| `elevator-lag/` | the elevator-lag sweep at the canonical entry |
| `ideal_engine/maneuvers.json` | the same policy on an instantaneous engine |
| `deep_entries/` | entries at 26 and 32 deg under both models |
| `riley_symmetric_stall_heatmaps.png` | the policy figure of the manuscript |
| `policy_paper_vs_newsom.png` | elevator policy: Riley, Riley + Newsom, difference |
| `cm_newsom_measured_vs_model.png` | digitised data beside the model |
| `logs/` | one log per step |

## Reproducing

    scripts/train_cm_newsom.sh <hostname>            # five policies, GPU, ~1 h 45 each on an RTX 4090
    scripts/run_cm_newsom_experiments.sh nominal     # everything that needs the nominal policy
    scripts/run_cm_newsom_experiments.sh retrain     # the retraining study, needs all five
    python scripts/paper1/paper_numbers.py results/7_cm_newsom    # every number the text quotes
    scripts/sync_cm_newsom_to_paper.sh               # copy figures and tables into stall-paper/

`paper_numbers.py` run on `results/6_riley_engine` prints the numbers of the
Riley-only manuscript, which is how its definitions were checked.

## Open points

1. The linear extrapolation and the 0.1375 conversion are ours. R. Bunge asked
   for the correction and has not yet reviewed either choice.
2. The irregular column above 25 deg. Smoothing the increment before
   extrapolating would remove it, and would require re-solving the five
   policies.
3. Re-measuring every quoted number exposed four sentences of the manuscript
   that were not true of the Riley-only model either; they dated from the
   model before Riley's thrust and had not been refreshed. All four now state
   what `text_checks.json` and `closed_loop_alpha.json` measure:
   - greedy execution "costs several times the altitude": it costs 2 %
     (0.4 m), through a pitch overshoot after the unstall;
   - level crossings "arrive at 0.5-1.2 deg/s, three orders of magnitude
     above the tolerance": they arrive at 0.6-6.5 deg/s, twelve times the
     tolerance or more;
   - the reversals happen "at the q = -20 deg/s they typically carry": the
     median is -28 deg/s;
   - the non-affine residual "0.6 %": 0.8 % on the Riley-only model, 0.4 %
     here, for a blend of the two elevator stops at the canonical entry.
4. Three entries of the manuscript's Appendix B did not match Riley's scan
   and were corrected there: `CD_o(0.5, -5 deg)` -0.3494 -> -0.3499,
   `CL_de(0.5, -5 deg)` 0.779 -> 0.768, `Cm_de(0.5, 40 deg)` -0.859 -> -0.877.
   The model always carried the right values; only the printed tables and the
   coefficient figure were off.
