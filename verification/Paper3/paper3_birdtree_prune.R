# =============================================================================
#  Paper 3 — scaling of longevity and metabolic rate in birds and mammals
#  Author:     Vasiliy Avdeev (independent researcher)
# =============================================================================
#
#  Copyright (c) 2026 Vasiliy Avdeev. Licensed under the MIT License -- see
#  LICENSE in this folder.
#  SPDX-License-Identifier: MIT
# =============================================================================
#  paper3_birdtree_prune.R — Paper 3: prune the BirdTree distribution to the
#  bird species of the sample.
#
#  Input (not in the repository; 464 MB): the first 1,000 trees of the "full
#  trees, Hackett backbone" distribution of Jetz et al. (2012), Nature 491,
#  444-448, downloaded from https://birdtree.org/downloads/
#  (data.vertlife.org/birdtree/Stage2/HackettStage2_0001_1000.zip, unpacked to
#  AllBirdsHackett1.tre; one Newick tree per line).
#
#  Sample: ../AnAge/anage_data.csv — Aves, data quality not 'low', body mass,
#  maximum longevity and metabolic rate all present; 167 species. Twenty-one
#  species carry a genus name in AnAge that differs from the BirdTree taxonomy
#  (BirdLife 2012); they are matched through the table below, each pair
#  confirmed by the English name in BLIOCPhyloMasterTax.csv.
#
#  Output: ../AnAge/p3_birdtree_hackett1000.tre — the 1,000 trees pruned to the
#  sample, tip labels as AnAge binomials with underscores; read by
#  paper3_birdtree.R. Also paper3_birdtree_prune.out.txt.
#
#  Requires: ape.   Usage: Rscript paper3_birdtree_prune.R [path/to/AllBirdsHackett1.tre]
# =============================================================================

suppressMessages(library(ape))
args <- commandArgs(FALSE)
f <- sub("--file=", "", grep("--file=", args, value = TRUE))
if (length(f)) setwd(dirname(normalizePath(f)))
targs <- commandArgs(TRUE)
if (!length(targs)) stop("give the full path to the unpacked file AllBirdsHackett1.tre from birdtree.org")
src <- targs[1]
sink("paper3_birdtree_prune.out.txt", split = TRUE)

## AnAge binomial -> BirdTree (BirdLife 2012) binomial
NAME_MAP <- c(
  "Acanthis flammea"        = "Carduelis flammea",
  "Haemorhous cassinii"     = "Carpodacus cassinii",
  "Haemorhous mexicanus"    = "Carpodacus mexicanus",
  "Hesperiphona vespertina" = "Coccothraustes vespertinus",
  "Spinus pinus"            = "Carduelis pinus",
  "Spinus tristis"          = "Carduelis tristis",
  "Poecile atricapillus"    = "Parus atricapillus",
  "Leiothlypis celata"      = "Vermivora celata",
  "Parkesia noveboracensis" = "Seiurus noveboracensis",
  "Setophaga americana"     = "Parula americana",
  "Setophaga caerulescens"  = "Dendroica caerulescens",
  "Setophaga citrina"       = "Wilsonia citrina",
  "Setophaga coronata"      = "Dendroica coronata",
  "Setophaga dominica"      = "Dendroica dominica",
  "Setophaga palmarum"      = "Dendroica palmarum",
  "Setophaga pinus"         = "Dendroica pinus",
  "Vermivora cyanoptera"    = "Vermivora pinus",
  "Melozone aberti"         = "Pipilo aberti",
  "Melozone fusca"          = "Pipilo fuscus",
  "Eolophus roseicapilla"   = "Cacatua roseicapilla",
  "Bubo scandiacus"         = "Bubo scandiaca"
)
stopifnot(!anyDuplicated(NAME_MAP))

d <- read.csv(file.path("..", "AnAge", "anage_data.csv"), sep = ";",
              fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = TRUE)
d$M <- suppressWarnings(as.numeric(d$`Body.mass..g.`))
d$T <- suppressWarnings(as.numeric(d$`Maximum.longevity..yrs.`))
d$P <- suppressWarnings(as.numeric(d$`Metabolic.rate..W.`))
d <- subset(d, Class == "Aves" & !is.na(M) & !is.na(T) & !is.na(P) &
               M > 0 & T > 0 & P > 0 & `Data.quality` != "low")
d$binom <- paste(d$Genus, d$Species)
d <- d[!duplicated(d$binom), ]
bt <- ifelse(d$binom %in% names(NAME_MAP), NAME_MAP[d$binom], d$binom)
bt_tip <- gsub(" ", "_", bt)
an_tip <- gsub(" ", "_", d$binom)
cat(sprintf("species in the sample: %d; renamed to the BirdTree taxonomy: %d\n",
            nrow(d), sum(d$binom %in% names(NAME_MAP))))

lines <- readLines(src)
cat(sprintf("trees read: %d (from %s)\n", length(lines), basename(src)))
out <- character(length(lines))
for (i in seq_along(lines)) {
  tr <- read.tree(text = lines[i])
  miss <- setdiff(bt_tip, tr$tip.label)
  if (length(miss)) stop(sprintf("tree %d lacks %d species: %s", i, length(miss), paste(miss, collapse = ", ")))
  tr <- keep.tip(tr, bt_tip)
  tr$tip.label <- an_tip[match(tr$tip.label, bt_tip)]
  out[i] <- write.tree(tr)
  if (i %% 100 == 0) cat(sprintf("  pruned %d\n", i))
}
writeLines(out, file.path("..", "AnAge", "p3_birdtree_hackett1000.tre"))
t1 <- read.tree(text = out[1])
cat(sprintf("pruned trees: %d; tips per tree: %d; ultrametric: %s; root age of tree 1: %.1f Myr\n",
            length(out), Ntip(t1), is.ultrametric(t1), max(node.depth.edgelength(t1))))
sink()
