# Cagan — Somatic mutation accumulation verification

**Monograph section:** §17.3
**Tested:** the mapping of structural entropy Σ(t) onto the somatic mutation burden, one component of the observable index of Σ (§17.3.1); a common damage level at death across 15 species — a transfer assumption (Appendix D.5.1.5, item 3), not a prediction of (S) alone; the invariant rate × T_max ≈ const under the consistent scaling of rates with the species (Appendix D.3.1).

**Mutation rate:** burden divided by the age of the individual, mean over the crypts of an individual, then over the individuals of the species — the estimator of Cagan et al. (2022), the same for all 15 species. Until December 2026 the scripts used the slope of a straight line with a free intercept for the ten species with individuals of different ages and burden/age for the other five; `cagan_robustness.py` still prints that estimate for comparison (φ ≈ −0.66 against −0.80).

**Data source:** Cagan et al. (2022) Nature 604:517–524
15 species including human, mouse, dog, cat, horse, naked mole-rat and others.
Supplementary Table 4: somatic substitution burden per crypt vs age.

---

## Scripts

| File | What it does |
|---|---|
| `cagan_verification.py` | Main script. Three figures: (1) Σ(t) trajectories — data scatter + regression + VBLS curve for species with sufficient age coverage; (2) mutation burden at the end of observation by species (bar chart); (3) human detail — Σ(t) over all 28 crypts + dΣ/dt. Also prints the age at which the within-species regression reaches zero load (ten species, 95% Fieller intervals) against the model. |
| `cagan_rateXtmax.py` | Analysis of the rate × T_max invariant over all 15 species (no species excluded), with T_max from AnAge and with the lifespan measure of Cagan et al. |
| `cagan_robustness.py` | Robustness of the 15-species estimate: leave-one-out, Student and bootstrap intervals of φ, two measures of lifespan, the cat's T_max (30 yr in AnAge against 19 and 17 yr), the earlier estimator of the rate. Output: `cagan_robustness.out.txt`. |

T_max for all species is the maximum longevity from AnAge (`../AnAge/anage_data.csv`), without corrections; the scripts read it from that file. The domestic ferret is listed in AnAge under *Mustela putorius*.

## Data

| File | Description |
|---|---|
| `Table_4.csv` | Cagan et al. (2022) Supplementary Table 4: species, age (yr), substitution burden per crypt, rate per year. Semicolon-delimited. |
| `Table_6_lifespan80.csv` | Cagan et al. (2022) Supplementary Table 6: the age by which 80% of the individuals reaching adulthood have died. Semicolon-delimited. |

## Figures

| File | Figure in monograph |
|---|---|
| `cagan_fig1_trajectories.png/.pdf` | Fig. 17.3.1 — Σ(t) trajectories per species: model shape, amplitude fitted per species to the individual means (shape is compared, not level) |
| `cagan_fig2_sigma_star.png/.pdf` | Fig. 17.3.3 — Mutation burden at the end of observation |
| `cagan_fig3_rateXtmax.png/.pdf` | Fig. 17.3.2 — Rate × T_max invariant |

## Run

```bash
python cagan_verification.py    # figures 1, 2
python cagan_rateXtmax.py       # figure 3 (rate × T_max analysis)
python cagan_robustness.py      # robustness of the 15-species estimate
```
All three scripts read `Table_4.csv` from the same directory and T_max from `../AnAge/anage_data.csv`; `cagan_rateXtmax.py` and `cagan_robustness.py` also read `Table_6_lifespan80.csv`. `cagan_verification.py` also produces a fourth, human-detail figure (Σ(t) over all 28 crypts) that is not embedded anywhere in the monograph text and is not included in this repository.

## Excluded from this repository

- `cagan_fig4_human.pdf`/`.png` — not cited or embedded anywhere in the monograph text.
