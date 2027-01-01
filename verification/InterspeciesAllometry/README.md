# InterspeciesAllometry — Cross-species lifecycle curves

**Monograph section:** Appendix D.3 (§D.3.1–D.3.6)
**What is shown:** full lifecycle trajectories E(t), R(t) for 11 mammalian species under a consistent time rescaling of the human calibration, by T_max and by T_ls; the initial dip in E(t) at t≈0, whose timing is proportional to lifespan; sensitivity of the dip to the initial external flux Φ_in(0). In this scheme t_B = T by construction, so the figures illustrate the shape of the life cycle and do not test it.

**Data source:** AnAge Build 15 (de Magalhães et al., 2024); physiological literature for species lacking metabolic data in AnAge.

---

## Scripts

| File | What it does |
|---|---|
| `lifecycle_comparison.py` | Integrates the full system (S) for 11 species under two variants of time rescaling (by T_max and by T_ls); model t_B equals the reference lifespan by construction. |
| `lifecycle_dip_analysis.py` | Analyzes the initial dip in E(t) present at the start of the trajectory, for all 11 species and in detail for *Homo sapiens*, under two Φ_in(0) regimes (0 and 0.45). |
| `lifecycle_phi_comparison.py` | Full lifecycle curves for all 11 species under the two Φ_in(0) regimes, scaled by T_ls; the resulting shift of t_B is 5.8% of lifespan in every species. |

## Figures

| File | Figure in monograph |
|---|---|
| `lifecycle_comparison.png/.pdf` | Fig. D.3.1 — full lifecycle dynamics, 11 species, two scaling variants |
| `lifecycle_dip_allspecies.png` | Fig. D.3.2 — initial E(t) dip, all 11 species |
| `lifecycle_dip_human.png` | Fig. D.3.3 — initial E(t) dip, detailed analysis for *Homo sapiens* |
| `lifecycle_phi_comparison.png/.pdf` | Fig. D.3.4 — full lifecycle curves under two Φ_in(0) regimes |

## Run

```bash
python lifecycle_comparison.py      # Fig. D.3.1
python lifecycle_dip_analysis.py    # Fig. D.3.2, D.3.3
python lifecycle_phi_comparison.py  # Fig. D.3.4
```
