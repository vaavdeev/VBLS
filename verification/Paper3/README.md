# Paper3 — scaling of longevity and metabolic rate in mammals and birds

Two scripts behind Appendix D.5.8 and D.5.9 of the monograph. The structural law a = 1 − χ requires the exponents of T_max ~ M^a and P ~ M^χ to add up to one. The scripts estimate the sum a + χ − 1 with its exact standard error, across all species of a class and within orders and families, in mammals and birds and in a second compilation. They were written for a companion article (in preparation), so the output also holds calculations that the monograph does not use.

| File | Content |
|---|---|
| `paper3_checks.py` | Ordinary least squares on log₁₀ data, in fifteen numbered sections listed in the header of the script. The printed output calls the sum a + χ − 1 *S*, the table of results calls it *delta*. |
| `paper3_checks.out.txt`, `paper3_checks_results.csv` | Output of the last run and its table of results. |
| `paper3_tax_pgls.R` | Phylogenetic control from the AnAge taxonomy alone: PGLS on a taxonomic proxy tree (order, family, genus; 25 random resolutions of the polytomies) and a model with nested random intercepts. |
| `paper3_tax_pgls.out.txt`, `paper3_tax_pgls_results.csv` | Output of the last run and its table of results. |

**Use in the monograph.** Appendix D.5.8 takes its numbers from sections 1–5, 7, 9–11, 14 and 15 of `paper3_checks.out.txt` and from `paper3_tax_pgls.out.txt`; Appendix D.5.9 takes the birds and the Escala compilation from section 13. Sections 6, 8 and 12 are not used in the monograph.

**Data:** `../AnAge/anage_data.csv` (AnAge Build 14, Tacutu et al., 2018) and `../Escala/escala_data.csv` (Escala, 2022, Sci. Rep. 12:2407).

**Run:** `python paper3_checks.py` (Python 3 with NumPy, SciPy and pandas; seconds) and `Rscript paper3_tax_pgls.R` (R with the packages `ape` and `nlme`; a few minutes). The random seeds are fixed, and the output is written next to the scripts.

**Named in the scripts but not in this folder:** `paper3_pgls_trees.R` (PGLS on real mammalian trees) and `paper3_figures.py` belong to the article and will be added with it. For the monograph, PGLS on real trees is computed by `../AnAge/p4_monograph_pgls.R`.
