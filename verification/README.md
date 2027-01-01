# VBLS — Verification Scripts

Supplementary materials for the monograph
**Boundaries: A Phenomenological Theory of the Viability Boundaries of Living Systems**
Vasiliy Avdeev, 2026

All scripts require Python 3.9+ with NumPy, SciPy, Matplotlib, Pandas.
Calibrated VBLS human parameters: σ₀ = 0.0162, α = 0.030 yr⁻¹ (April 2026).

---

## Directory structure

| Folder | What is verified | Data source | Section in monograph |
|---|---|---|---|
| [Gompertz/](Gompertz/) | The Gompertz law on the full system (S): populations with a spread of the repair reserve at age 50 (Weibull, log-normal) and of the wear rates, integrated on the full field; life-table mortality rate, Gompertz slope b = k_W·ν_eff, slowing of mortality growth under a spread of ν_eff | Calibrated (S) parameters for *Homo sapiens* (§17.1); no external dataset | §16.2.4, §16.2.7 (Fig. 16.2) |
| [MAN/](MAN/) | Full system (S) calibration for human lifespan; parameter sensitivity; α sensitivity; E-channel ceiling under R-channel suppression; g(E) functional-form sensitivity | WHO 2023 longevity data | §17.1, Appendix D.6 |
| [Whittemore/](Whittemore/) | Interspecies telomere shortening; computed telomere residual at T_max; lifespan at one common threshold across 9 species | Whittemore et al. (2019) PNAS | §17.2 |
| [Cagan/](Cagan/) | Somatic mutation accumulation as one component of the Σ index; rate × T_max invariant across 15 species | Cagan et al. (2022) Nature 604:517 | §17.3 |
| [Escala/](Escala/) | Four allometric scaling tests (Kleiber, longevity, Rubner invariant) on 94 non-human mammal species; human exceptionalism anomaly | Escala (2022) Sci. Rep. 12:2407 | Appendix D.1 |
| [HUNT/](HUNT/) | VO₂max decline in humans (HUNT3/HUNT4 cohorts): two descriptions, through η_abs and through Σ(t) | Loe et al. (2013); Stensvold et al. (2020) | Appendix D.2 |
| [InterspeciesAllometry/](InterspeciesAllometry/) | Full lifecycle curves E(t), R(t) for 11 species under two scaling conventions; initial-dip analysis | AnAge Build 15 + physiological literature | Appendix D.3 |
| [Bertalanffy/](Bertalanffy/) | Mass-based fish growth: VBLS vs. classical von Bertalanffy growth function, Atlantic cod | ICES DATRAS NS-IBTS | Appendix D.4 |
| [AnAge/](AnAge/) | Cross-species T_max allometry on 318/111 Mammalia (AnAge Build 15); allometric anomalies; attenuation-bias Monte Carlo | de Magalhães et al. (2024) AnAge Build 15 | §17.4, Appendix D.5 |
| [Alpha_optimum/](Alpha_optimum/) | The memory-sensitivity optimum α\* and its relation to the switch of the dominant death channel from R to E (exact when both lifetime branches are monotone); monotonicity of the branches; the sufficient threshold α &lt; α_guar; counterexamples without saturated restoration; stability and residual checks | Calibrated (S) parameters for *Homo sapiens* (§17.1) | Appendix G, §8.2.1 |
| [Dormancy/](Dormancy/) | Maximal dormancy time in anabiosis by formula (12.11), with the temperature corrections of Section 12.2 (activation energy 1.0–1.35 eV) | Values of Table E.1 | Appendix E.4 |
| [Paper1/](Paper1/) | Numbers and figures for the article on the permanent-trace principle: illustrative trajectory and explicit bound; memory-sensitivity scan; permanent versus decaying memory kernels | Illustrative parameter set (§17.1) | §9.5, §12.1.2, Appendix A |
| [Paper2/](Paper2/) | Numbers and figures of the article on the living start: exact thresholds of its four conditions, the boundary of the condition on the reserve, violated conditions in a stationary environment, undamaged starts that begin to age late or never, a start that lies in the viability kernel and is not a living start | Illustrative parameter set (§17.1) | §11, Appendix A |
| [Paper3/](Paper3/) | Scripts, results and figures of the article on lifetime energy expenditure per gram in birds and mammals: the defect a + χ − 1 across species, within orders and families and on published phylogenies, for two compilations of lifespans; the ratio restriction and the decomposition of p_scale (MIT License) | AnAge Build 15; Escala (2022) Sci. Rep. 12:2407; Upham et al. (2019) PLoS Biol. 17:e3000494 | Appendix D.5.8, D.5.9 |

Each folder has its own `README.md` with the exact script→figure mapping and run instructions.

## Root-level files

| File | Description |
|---|---|
| `anage_data.csv` | AnAge Build 15 (semicolon-delimited) — input for `lifetime_near_Mmin.py`. |
| `lifetime_near_Mmin.py` / `.png` | Numerical verification of t_B vs. repair capacity ρ near the viability boundary ℳ_min (§15.2.2, Appendix A remark). |

## Citation

If you use these scripts, please cite the monograph:

Avdeev, V. (2026). *Boundaries: A Phenomenological Theory of the Viability Boundaries of Living Systems*. Zenodo. https://doi.org/10.5281/zenodo.21339795

## License

CC BY-NC-ND 4.0 — see [../LICENSE](../LICENSE). Matches the `SPDX-License-Identifier: CC-BY-NC-ND-4.0` header in every script. The scripts in [Paper3/](Paper3/) are the exception: they are under the MIT License, see the LICENSE file in that folder.
