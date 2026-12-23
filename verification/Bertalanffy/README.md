# Bertalanffy — Fish growth dynamics: VBLS vs. von Bertalanffy growth function

**Monograph section:** Appendix D.4 (§D.4.1–D.4.8)
**What is compared:** the mass-based growth trajectory M(t) with a decaying assimilation term η_abs(t)=exp(−α_eff·t), which reduces to the classical von Bertalanffy growth function (VBGF) as α_eff→0. Mass then grows, peaks and declines; VBGF has no decline. The data do not separate the two descriptions (App. D.4.7).

**Data source:** ICES DATRAS North Sea International Bottom Trawl Survey (NS-IBTS), 1989–2026, Atlantic cod (*Gadus morhua*), 38,993 individual records with age and mass. [DATRAS data portal](https://www.ices.dk/data/data-portals/Pages/DATRAS.aspx).

---

## Scripts

| File | What it does |
|---|---|
| `mass_cod_EN.py` | Main, currently-cited script. Fits the VBLS mass equation (§18.5, eq. 18.2) and the classical VBGF to individual mass-at-age records; produces the three-panel comparison figure. The effective rate is fixed at α_eff = 0.042 yr⁻¹, the value of an earlier length-based fit to the same data. Also prints the mass–length allometry (App. D.4.2). |
| `alpha_profile.py` | What the data allow for α_eff: the best value, the 95% interval and ΔAIC for the length and mass fits, with and without weights (App. D.4.3, D.4.7). Console only. |

## Data

| File | Description |
|---|---|
| `Unaggregated trawl and biological information_2026-04-27 11_14_11.csv` | Raw DATRAS NS-IBTS records (age, length, weight per individual). Read directly by `mass_cod_EN.py`. |
| `Disclaimer_Unaggregated trawl and biological information_2026-04-27 11_14_11.txt` | ICES data-use disclaimer accompanying the CSV download (citation requirements, national submission list). |
| `iphc-2025-tsd-031.xlsx` | IPHC Pacific halibut survey data (§D.4.8). Kept for reference even though the halibut analysis itself is not carried out in this repository (see below) — the monograph describes this dataset's structure directly. |

## Figures

| File | Figure in monograph |
|---|---|
| `mass_cod_EN.png` | Fig. D.4.1 — VBLS vs. VBGF mass growth, Atlantic cod |

## Run

```bash
python mass_cod_EN.py
python alpha_profile.py
```

## Excluded from this repository

- `DATRAS_dataproducts_units.pdf` — ICES technical documentation, distributed under separate terms that prohibit reproduction without permission (unlike the "Data" itself, which is CC BY 4.0). Not read by any script here; see the [DATRAS data portal](https://www.ices.dk/data/data-portals/Pages/DATRAS.aspx) instead.
- A synthetic-data proof-of-concept script (`vbls_fish_comparison.py`, `np.random.seed`-generated, not real measurements) and its figures, superseded by `mass_cod_EN.py`.
- `vbls_halibut_iphc.py`/`.png` — the halibut analysis the monograph explicitly describes as not carried out (§D.4.8, missing individual identifiers in the IPHC data); `iphc-2025-tsd-031.xlsx` itself is kept (see Data table above).
- `vbls_two_species_EN.py`/`.png`, `vbls_vs_vbgf_cod.png`, `vbls_repro_analytical.png` — outputs of the excluded synthetic/halibut scripts above.
- `vbls_datras_analysis.py`/`vbls_datras_real.png`, `vbls_longevity_4species.py`/`.png`, `vbls_maturation_3species.py`/`.png` — not cited anywhere in the monograph text; not part of the published verification.
