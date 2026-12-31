"""Regenerate the CM_MODEL=newsom column and check the plant against it.

SOURCE. Newsom, Satran and Johnson, NASA TP-2011 (1982), Figs. 45(a) and
45(b), elevator 0 deg, complete airplane, moments about 0.25 chord (Riley's
reference too). Read by hand-placed axis calibration on the scanned plot.

WHAT IS MEASURED. Two power levels: propeller off, and CT = 0.11. Newsom's CT
is an effective thrust, (drag prop off - drag prop running)/(q S); Riley's is
shaft thrust. Riley's own CD columns fall by 0.80 CT cos(alpha), so Newsom's
0.11 is taken as 0.11/0.80 = 0.1375 on Riley's scale. That conversion is ours.

It rests on two things this script checks or records:

  * Riley's power-on drag column IS his power-off column minus
    0.80 * 0.5 * cos(alpha), at every breakpoint, to the four decimals he
    prints (check_drag_structure below). So in his model 80% of the shaft
    thrust appears as drag reduction, which is Newsom's definition of CT.
  * The lift data agree. Read off Newsom's Fig. 44 (flaps up), the power
    increment in CL at alpha = 21.2, 26.3 and 31.6 deg is 0.23, 0.19 and 0.17,
    mean 0.20. Riley's CL_o columns, which grow by 3.0 * CT * sin(alpha),
    predict a mean of 0.18 at CT = 0.1375 and 0.15 at CT = 0.11. A consistency
    check and no more: the two power-off lift curves differ in shape.

WHAT IS NOT. Everything above CT = 0.1375 is a straight-line extrapolation, a
factor 3.6 at CT = 0.5. It multiplies the reading error by the same factor.

Only the INCREMENT is used: the two reports disagree on the power-off moment,
and the rest of the model is Riley's.

Usage:  PYTHONPATH=src python scripts/verify/verificar_cm_newsom.py
"""
import sys

import numpy as np

from symmetric_stall.aircraft.symmetric_full_grumman import SymmetricFullGrumman

ALPHA = [-9.1, -6.3, -4.3, -1.4, 0.7, 2.6, 5.5, 7.5,
         10.6, 12.6, 15.7, 21.1, 26.1, 31.3, 36.2, 41.0]
CM_OFF = [.144, .100, .079, .061, .039, .011, -.031, -.060,
          -.084, -.120, -.202, -.273, -.399, -.521, -.581, -.673]
CM_ON = [.150, .105, .086, .057, .051, .029, -.018, -.037,
         -.072, -.140, -.229, -.343, -.463, -.530, -.621, -.646]
CT_ON = 0.11 / 0.80


def newsom_column(plant) -> np.ndarray:
    """Riley's Cm_o plus the increment, both at CT = 0.5, on Riley's nodes."""
    nodes = np.rad2deg(plant._CL_O_ALPHA_RAD)
    delta = np.interp(nodes, ALPHA, CM_ON) - np.interp(nodes, ALPHA, CM_OFF)
    return plant._CM_O_TABLE + delta * (0.5 / CT_ON)


def check_drag_structure(plant) -> float:
    """Worst departure of Riley's power-on drag from CD_off - 0.80 CT cos(alpha)."""
    alpha = plant._CL_O_ALPHA_RAD
    model = plant._CD_O_TABLE - 0.80 * 0.5 * np.cos(alpha)
    return float(np.abs(model - plant._CD_O_TABLE_CT05).max())


def main() -> int:
    plant = SymmetricFullGrumman()
    drag = check_drag_structure(plant)
    print(f"Riley CD_o(0.5) = CD_o(0) - 0.80*0.5*cos(alpha): worst {drag:.1e} "
          f"({'holds' if drag < 1e-4 else 'DOES NOT HOLD'})")
    if drag >= 1e-4:
        return 1
    want = newsom_column(plant)
    have = plant._CM_O_TABLE_CT05_NEWSOM
    for a, r, w, h in zip(np.rad2deg(plant._CL_O_ALPHA_RAD),
                          plant._CM_O_TABLE_CT05_RILEY, want, have):
        print(f"  alpha {a:+5.0f}   riley {r:+.4f}   newsom {w:+.4f}   code {h:+.4f}")
    worst = float(np.abs(want - have).max())
    print(f"{'MATCH' if worst < 6e-5 else 'DIFFER'} (worst {worst:.1e})")
    return 0 if worst < 6e-5 else 1


if __name__ == "__main__":
    sys.exit(main())
