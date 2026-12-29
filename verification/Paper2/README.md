# Paper2 — numbers and figures for the article on the living start

Script, saved output and figures of the article

V. Avdeev (2026), **Living start: when a self-maintaining dissipative system begins as a living one** (preprint in preparation).

The article takes the model of the monograph and states when a system of this class starts in a state that is self-sustaining at the start time. Four conditions define such a start: on the repair reserve, on the export of damage, on the provisioning of memory and on the inflow. The script computes the numbers and the figures of the article and of its Supplementary Material.

## Files

| File | Content |
|---|---|
| `paper2_numbers.py` | Integrates the exact vector field of the canonical system (Appendix A.1 of the monograph, equations (1)–(5) of the article) in stationary environments. The restoration term carries max(0, 1 − Σ), g(E) is clipped to [0, 1], and the state is not projected onto [0, 1]. Thresholds are computed in rational arithmetic, the joint threshold of the inflow in 40-digit decimal arithmetic. |
| `paper2_numbers.out.txt` | Output of the last run, in eight sections: (1) exact values of the illustrative parameter set, among them Σ_crit and the attractor of the reserve; (2) the thresholds of the inflow, Proposition 2; (3) two undamaged starts with a stationary potential, Example 1: one that never accumulates damage and one that does so after a damage-free window; (4) violated conditions in a stationary environment, Table 2, with the bounds of Propositions 1(ii) and 3; (5) the time guaranteed by Proposition 1(i), next to the reserve boundary and for the configuration of Table 1; (6) a start that stays in the living set for ever and is not a living start, Proposition 5(c); (7) values used in the Supplementary Material; (8) inflows at which an undamaged living start later loses its reserve, used in the Discussion. |
| `paper2_fig1.png` | Fig. 1 of the article. The three factors of the set of living starts: (a) the condition on the reserve, (b) the condition on export, (c) the two conditions on the inflow. |
| `paper2_fig2.png` | Fig. 2 of the article. Trajectories in a stationary environment: (a) a living start, (b) a start that violates the condition on the reserve, (c) two undamaged starts. |

The output uses the names of the monograph: Barrier I is the condition on the reserve, Barrier II the one on export, Barrier III the one on provisioning.

## Run

```
python paper2_numbers.py
```

Python 3 with NumPy, SciPy and Matplotlib; about ten seconds. The output file and the figures are written next to the script. With Python 3.13.2, NumPy 1.26.4, SciPy 1.17.0 and Matplotlib 3.10.1 the run reproduces the saved files byte for byte.

## Parameters

The illustrative parameter set of the monograph (Section 17.1) in a stationary environment, time in model units. The values illustrate the statements and have no biological status.

## Related sections of the monograph

Section 11 (the boundary, the barriers and the domain of viable configurations), Section 17.1 (parameter values), Appendix A (the model and the finiteness theorem).

## Licence

CC BY-NC-ND 4.0, see [../../LICENSE](../../LICENSE).
