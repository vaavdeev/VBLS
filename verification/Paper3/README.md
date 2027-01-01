# Paper3 — lifetime energy expenditure per gram in birds and mammals

Scripts, results and figures of the article

V. Avdeev (2026), **Lifetime energy expenditure per gram in birds and mammals: in mammals, its mass dependence changes with the lifespan data** (preprint in preparation).

The rate-of-living theory needs the exponents of T_max ~ M^a and P ~ M^χ to add up to one. The scripts estimate the defect δ = a + χ − 1 as one slope with its exact standard error, across species, within orders and families and on published phylogenies, for the AnAge database and for a second compilation. Every number in the article is taken from the output files in this folder.

## Files

| Script | What it computes | Output | Time |
|---|---|---|---|
| `paper3_checks.py` | Ordinary least squares, fixed effects of order and family, measurement error, data quality, the second compilation, shared species, the ratio restriction and the decomposition of the slope on mass-specific metabolic rate. Fifteen numbered sections, listed in the header. The printed output calls the defect *S*, the table of results calls it *delta*. | `paper3_checks.out.txt`, `paper3_checks_results.csv` | seconds |
| `paper3_pgls_trees.R` | Mammals: phylogenetic generalized least squares (PGLS) on the Open Tree of Life topology, with Grafen branch lengths and with node ages from published chronograms; subsets by data quality. | `paper3_pgls_trees.out.txt`, `…_results.csv` | seconds |
| `paper3_upham.R` | Mammals of both compilations and the species they share: PGLS on the maximum clade credibility tree of the DNA-only phylogenies of Upham et al. (2019). | `paper3_upham.out.txt`, `…_results.csv` | half a minute |
| `paper3_tax_pgls.R` | Both classes: PGLS on a tree built from the AnAge taxonomy (25 random resolutions of the polytomies) and nested random intercepts. | `paper3_tax_pgls.out.txt`, `…_results.csv` | 2 minutes |
| `paper3_birdtree_prune.R`, then `paper3_birdtree.R` | Birds: PGLS on the first 1,000 trees of Jetz et al. (2012). The first script prunes the downloaded trees to the sample, the second fits the models on every tree. | `paper3_birdtree_prune.out.txt`; `paper3_birdtree.out.txt`, `…_results.csv` (every tree), `…_summary.csv` | 20 minutes |
| `paper3_within_order.R` | Within-order estimates that take account of the relatedness of species inside an order: PGLS with an intercept for each order on the trees listed above. Also two fits with Pagel's λ fixed at 1, the mean and the median over the bird trees, and the contrast of passerines with other birds. | `paper3_within_order.out.txt`, `…_results.csv` | a minute |
| `paper3_provenance.py` | Compares the mammal lifespans of the second compilation with the records of Carey and Judge (2000), online edition. | `paper3_provenance.out.txt` | a few seconds, after the page has been downloaded |
| `paper3_labels.py` | Reads which metabolic rate (basal or resting) the online AnAge entries report for the species of the sample. Without arguments it only summarises the saved file. | `paper3_labels.csv`, `paper3_labels.out.txt` | seconds; ten minutes with `--refresh` |
| `paper3_figures.py` | Figures 1–3 and S1, drawn from the tables of results above. | `paper3_fig1.png` … `paper3_figS1.png`, `paper3_figures.out.txt` | seconds |

## Run

Python 3 with NumPy, SciPy, pandas and Matplotlib; R with the packages `ape` and `nlme`. The article used Python 3.13 and R 4.6.1 (ape 5.8.1, nlme 3.1-169).

```
python paper3_checks.py
Rscript paper3_pgls_trees.R
Rscript paper3_upham.R
Rscript paper3_tax_pgls.R
Rscript paper3_within_order.R
python paper3_figures.py
```

These six commands need no downloads and reproduce the saved output; the random seeds are fixed. Each script writes its results next to itself. One line of `paper3_within_order.R`, the birds on 1,000 trees, needs the bird phylogenies (see Data): without them the script prints the other lines and leaves its saved files as they are.

## Data

| Data | File | Source and licence |
|---|---|---|
| AnAge, Build 15 | `../AnAge/anage_data.csv` | de Magalhães et al. (2024), *Nucleic Acids Research* 52(D1), D900–D908, https://doi.org/10.1093/nar/gkad927; CC BY 3.0. Earlier releases of this repository and the first files of version 2.0.0 of the monograph call the same file Build 14. |
| Second compilation | `../Escala/escala_data.csv` | Escala (2022), *Scientific Reports* 12, 2407, https://doi.org/10.1038/s41598-022-06390-6; CC BY 4.0. The values were compiled by Atanasov (2012). |
| Open Tree of Life topology and the dated tree | `../AnAge/p4_pgls_cache.RData`, `../AnAge/p4_datelife_tree.RData` | Hinchliff et al. (2015), through the R package rotl; node ages through DateLife (Sánchez Reyes et al., 2024). |
| Tree of Upham et al. (2019) | `p3_upham_dna_mcc_pruned.tre` | Pruned to the 344 species used here. Data archive https://doi.org/10.5061/dryad.tb03d03, CC0. |

Two sources are not redistributed here, because we found no licence that allows it:

- **Bird phylogenies.** Download `HackettStage2_0001_1000.zip` ("full trees, Hackett backbone") from https://birdtree.org/downloads/, unpack it and pass the full path of `AllBirdsHackett1.tre` to `paper3_birdtree_prune.R`. `paper3_birdtree.R` and `paper3_within_order.R` read the pruned trees. The results for every tree are in `paper3_birdtree_results.csv`.
- **Longevity records of Carey and Judge (2000).** `paper3_provenance.py` downloads the table page itself. If the download fails, save the page in a browser and give the path of the file as the first argument.

## Licence

The scripts in this folder are under the MIT License (see `LICENSE`). The rest of the repository keeps its own licence, CC BY-NC-ND 4.0.

## Use in the monograph

Appendix D.5.8 of the monograph (V. Avdeev, *Boundaries: A Phenomenological Theory of the Viability Boundaries of Living Systems*, https://doi.org/10.5281/zenodo.21339795) takes its numbers from sections 1–5, 7, 9–11, 14 and 15 of `paper3_checks.out.txt` and from `paper3_tax_pgls.out.txt`; Appendix D.5.9 takes the birds and the second compilation from section 13. PGLS for the monograph is computed by `../AnAge/p4_monograph_pgls.R`.
