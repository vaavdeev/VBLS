# =============================================================================
#  Paper 3 — scaling of longevity and metabolic rate in birds and mammals
#  Author:     Vasiliy Avdeev (independent researcher)
# =============================================================================
#
#  Copyright (c) 2026 Vasiliy Avdeev. Licensed under the MIT License -- see
#  LICENSE in this folder.
#  SPDX-License-Identifier: MIT
# =============================================================================
#  paper3_upham.R — Paper 3: PGLS for mammals on the species-level phylogeny of
#  Upham, Esselstyn and Jetz (2019), PLoS Biology 17(12), e3000494.
#
#  Tree: maximum clade credibility (MCC) tree of the DNA-only phylogenies, 4,098
#  species, node-dated backbone (MamPhy_fullPosterior_BDvr_DNAonly_4098sp_
#  topoFree_NDexp_MCC_v2_target.tre). The authors of the phylogenies note that MCC
#  trees make sense for the DNA-only data set and not for the completed one, in
#  which species without DNA data are placed by taxonomy
#  (data archive: https://doi.org/10.5061/dryad.tb03d03, CC0; copies of the MCC
#  trees: https://github.com/n8upham/MamPhy_v1, folder _DATA).
#
#  Input:  p3_upham_dna_mcc_pruned.tre next to this script, the tree pruned to the
#          species of the two data sets. If the file is missing, the script prunes the
#          full tree given as the first argument, or downloads the full tree.
#  Data:   ../AnAge/anage_data.csv — Mammalia excluding Chiroptera, data quality not
#          'low', body mass, maximum longevity and metabolic rate all present;
#          ../Escala/escala_data.csv — the second compilation, mammals other than humans.
#
#  Fits: ordinary least squares and PGLS (Pagel's lambda by maximum likelihood;
#  nlme::gls with ape::corPagel), as in paper3_pgls_trees.R, for
#    AnAge, the second compilation: delta, a, chi, b_PM, b1, b2, tests of H_ratio, H_strict
#    shared species: the slope of log10(T_AnAge / T_second) on log10 M (metabolic rate and
#    mass of AnAge), which is the difference of the two defects, and the two defects
#
#  Requires: ape, nlme.   Usage: Rscript paper3_upham.R [path/to/full/tree]
#  Output:   paper3_upham.out.txt, paper3_upham_results.csv
# =============================================================================

suppressMessages({library(ape); library(nlme)})
options(width = 140)
args <- commandArgs(FALSE)
f <- sub("--file=", "", grep("--file=", args, value = TRUE))
targs <- commandArgs(TRUE)
if (length(targs)) targs <- normalizePath(targs)
if (length(f)) setwd(dirname(normalizePath(f)))

PRUNED <- "p3_upham_dna_mcc_pruned.tre"
URL <- paste0("https://raw.githubusercontent.com/n8upham/MamPhy_v1/master/_DATA/",
              "MamPhy_fullPosterior_BDvr_DNAonly_4098sp_topoFree_NDexp_MCC_v2_target.tre")

## AnAge binomial -> tree binomial
MAP_ANAGE <- c(
  "Micaelamys namaquensis"  = "Aethomys namaquensis",
  "Carlito syrichta"        = "Tarsius syrichta",
  "Cryptomys damarensis"    = "Fukomys damarensis",
  "Equus asinus"            = "Equus africanus",
  "Erethizon dorsatus"      = "Erethizon dorsatum",
  "Galagoides demidoff"     = "Galagoides demidovii",
  "Galerella sanguinea"     = "Herpestes sanguineus",
  "Puma yagouaroundi"       = "Herpailurus yagouaroundi",
  "Taurotragus oryx"        = "Tragelaphus oryx",
  "Zaglossus bruijni"       = "Zaglossus bruijnii"
)

## name as printed in the second compilation -> tree binomial (typing errors and synonyms)
MAP_SECOND <- c(
  "Antechinomuslaniger"        = "Antechinomys laniger",
  "Antechinusmacdonnellensis"  = "Pseudantechinus macdonnellensis",
  "Antilopaamericana"          = "Antilocapra americana",
  "Bubaluscaffer"              = "Syncerus caffer",
  "Canisfamiliaris"            = "Canis lupus",
  "Chinchillalaniger"          = "Chinchilla lanigera",
  "Elephasmaximum"             = "Elephas maximus",
  "Equuscabalus"               = "Equus caballus",
  "Hylobaterlar"               = "Hylobates lar",
  "Isodonmacroourus"           = "Isoodon macrourus",
  "Manistricuspis"             = "Phataginus tricuspis",
  "Microtusminutus"            = "Micromys minutus",
  "Mustelavison"               = "Neovison vison",
  "Neotomacirenea"             = "Neotoma cinerea",
  "Perognahtushispidus"        = "Chaetodipus hispidus",
  "Pteropuspolicephalus"       = "Pteropus poliocephalus",
  "Sacrophilusharrisii"        = "Sarcophilus harrisii",
  "Sulvilagusaudubonii"        = "Sylvilagus audubonii",
  "Tachiglossusaculeatus"      = "Tachyglossus aculeatus",
  "Tayassutajacu"              = "Pecari tajacu",
  "Vampyropslineatus"          = "Platyrrhinus lineatus",
  "Zaglossusbruijni"           = "Zaglossus bruijnii"
)

## ---------------------------------------------------------------- data -----
num <- function(x) suppressWarnings(as.numeric(x))
letters_only <- function(x) tolower(gsub("[^A-Za-z]", "", x))

d <- read.csv(file.path("..", "AnAge", "anage_data.csv"), sep = ";",
              fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = TRUE)
d$M <- num(d$`Body.mass..g.`); d$T <- num(d$`Maximum.longevity..yrs.`); d$P <- num(d$`Metabolic.rate..W.`)
d <- subset(d, Class == "Mammalia" & Order != "Chiroptera" & !is.na(M) & !is.na(T) & !is.na(P) &
               M > 0 & T > 0 & P > 0 & `Data.quality` != "low")
d$binom <- paste(d$Genus, d$Species)
d$tip <- ifelse(d$binom %in% names(MAP_ANAGE), MAP_ANAGE[d$binom], d$binom)
d$key <- letters_only(d$binom)

e <- read.csv(file.path("..", "Escala", "escala_data.csv"), sep = ";",
              fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = TRUE)
e <- e[grepl("^MAMMAL", toupper(e$Class)) & !grepl("sapiens", e$Species, ignore.case = TRUE), ]
e$M <- 1000 * num(e$`M.kg.`); e$T <- num(e$`Tls_calc.yr.`); e$P <- num(e$`P.kJ.day.`) / 86.4
e$key <- letters_only(e$Species)
names(MAP_SECOND) <- letters_only(names(MAP_SECOND))
stopifnot(!anyDuplicated(d$binom), !anyDuplicated(e$key), all(names(MAP_SECOND) %in% e$key))

## --------------------------------------------------------------- tree ------
species_of <- function(tip) sub("^([^_]+)_([^_]+)_.*$", "\\1 \\2", tip)
if (!file.exists(PRUNED)) {
  src <- if (length(targs)) targs[1] else { t <- tempfile(fileext = ".tre"); download.file(URL, t, mode = "wb", quiet = TRUE); t }
  full <- read.nexus(src)
  if (inherits(full, "multiPhylo")) full <- full[[1]]
  full$tip.label <- species_of(full$tip.label)
  stopifnot(!anyDuplicated(full$tip.label), all(MAP_ANAGE %in% full$tip.label), all(MAP_SECOND %in% full$tip.label))
  flat <- setNames(full$tip.label, letters_only(full$tip.label))
  want <- union(d$tip, ifelse(e$key %in% names(MAP_SECOND), MAP_SECOND[e$key], flat[e$key]))
  small <- keep.tip(full, intersect(full$tip.label, want))
  small$tip.label <- gsub(" ", "_", small$tip.label)
  write.tree(small, PRUNED, digits = 8)
}
tr <- read.tree(PRUNED)
tr$tip.label <- gsub("_", " ", tr$tip.label)
flat <- setNames(tr$tip.label, letters_only(tr$tip.label))
e$tip <- ifelse(e$key %in% names(MAP_SECOND), MAP_SECOND[e$key], flat[e$key])

sink("paper3_upham.out.txt", split = TRUE)
cat("Paper 3 — PGLS for mammals on the DNA-only MCC tree of Upham et al. (2019)\n")
cat(sprintf("R %s; ape %s; nlme %s\n", paste(R.version$major, R.version$minor, sep = "."),
            as.character(packageVersion("ape")), as.character(packageVersion("nlme"))))
cat(sprintf("pruned tree: %d species, root age %.1f Myr\n", length(tr$tip.label), max(node.depth.edgelength(tr))))
cat(sprintf("AnAge, mammals without bats: %d species, %d renamed (%s)\n", nrow(d), sum(d$tip != d$binom),
            paste(sprintf("%s -> %s", d$binom, d$tip)[d$tip != d$binom], collapse = "; ")))
cat(sprintf("  not in the tree (%d): %s\n", sum(!d$tip %in% tr$tip.label), paste(d$binom[!d$tip %in% tr$tip.label], collapse = "; ")))
cat(sprintf("second compilation, mammals: %d species, %d matched through the name table\n", nrow(e), length(MAP_SECOND)))
miss <- is.na(e$tip) | !e$tip %in% tr$tip.label
cat(sprintf("  not in the tree (%d): %s\n", sum(miss), paste(e$Species[miss], collapse = "; ")))

logs <- function(x) {
  x$logM <- log10(x$M); x$logT <- log10(x$T); x$logP <- log10(x$P)
  x$logPM <- x$logP - x$logM; x$logR <- x$logT + x$logP - x$logM
  x
}
d <- logs(d); e <- logs(e)
sh <- merge(d[, c("key", "tip", "logM", "logT", "logP", "logR")], data.frame(key = e$key, logT2 = e$logT), by = "key")
sh$pair <- sh$logT - sh$logT2
sh$logR2 <- sh$logT2 + sh$logP - sh$logM
cat(sprintf("shared species without bats: %d\n", nrow(sh)))

align <- function(dat) {
  dat <- dat[!is.na(dat$tip) & dat$tip %in% tr$tip.label, ]
  stopifnot(!anyDuplicated(dat$tip))
  t <- keep.tip(tr, dat$tip)
  dat <- dat[match(t$tip.label, dat$tip), ]
  rownames(dat) <- dat$tip
  dat$sp <- factor(dat$tip, levels = t$tip.label)
  list(dat = dat, tree = t)
}

## ------------------------------------------------------------- fitting -----
pgls <- function(fml, S) {
  best <- NULL
  for (start in c(0.95, 0.8, 0.5, 0.1)) {
    m <- tryCatch(gls(fml, data = S$dat, method = "ML",
                      correlation = corPagel(start, phy = S$tree, form = ~sp, fixed = FALSE)), error = function(e) NULL)
    if (!is.null(m) && (is.null(best) || as.numeric(logLik(m)) > as.numeric(logLik(best)) + 1e-8)) best <- m
  }
  stopifnot(!is.null(best))
  best
}
lam <- function(m) as.numeric(coef(m$modelStruct$corStruct, unconstrained = FALSE)[1])
wald <- function(fit, L, rhs, n, k) {
  b <- coef(fit); V <- vcov(fit)
  L <- matrix(L, nrow = length(rhs), byrow = TRUE)
  dv <- as.vector(L %*% b - rhs); M <- L %*% V %*% t(L); q <- length(rhs)
  Fs <- as.vector(t(dv) %*% solve(M) %*% dv) / q
  list(est = dv, se = sqrt(diag(M)), F = Fs, p = pf(Fs, q, n - k, lower.tail = FALSE))
}

RES <- list()
add <- function(set, method, quantity, est, se = NA, p = NA, lambda = NA, n = NA)
  RES[[length(RES) + 1]] <<- data.frame(set = set, method = method, quantity = quantity, estimate = as.numeric(est),
                                        se = as.numeric(se), p = as.numeric(p), lambda = as.numeric(lambda), n = n)
simple <- function(sname, S, q, y, x) {
  fml <- as.formula(paste(y, "~", x)); n <- nrow(S$dat)
  o <- summary(lm(fml, data = S$dat))$coefficients[x, ]
  m <- pgls(fml, S); tt <- summary(m)$tTable[x, ]
  cat(sprintf("%-30s %+.4f +- %.4f (p=%7.1e)   %+.4f +- %.4f (p=%7.1e) lambda=%.3f\n",
              q, o[1], o[2], o[4], tt["Value"], tt["Std.Error"], tt["p-value"], lam(m)))
  add(sname, "OLS", q, o[1], o[2], o[4], NA, n)
  add(sname, "PGLS", q, tt["Value"], tt["Std.Error"], tt["p-value"], lam(m), n)
}

TARGETS <- list(delta = c("logR", "logM"), a = c("logT", "logM"), chi = c("logP", "logM"), b_PM = c("logT", "logPM"))
for (sname in c("AnAge, mammals without bats", "second compilation, mammals")) {
  S <- align(if (startsWith(sname, "AnAge")) d else e); g <- S$dat; n <- nrow(g)
  cat(sprintf("\n==================== %s  n=%d ====================\n%-30s %-36s %s\n", sname, n, "", "OLS", "PGLS"))
  for (q in names(TARGETS)) simple(sname, S, q, TARGETS[[q]][1], TARGETS[[q]][2])
  for (meth in c("OLS", "PGLS")) {
    fit <- if (meth == "OLS") lm(logT ~ logP + logM, data = g) else pgls(logT ~ logP + logM, S)
    b <- coef(fit); se <- sqrt(diag(vcov(fit)))
    h1 <- wald(fit, c(0, 1, 1), 0, n, 3); h2 <- wald(fit, c(0, 1, 0, 0, 0, 1), c(-1, 1), n, 3)
    lmb <- if (meth == "PGLS") lam(fit) else NA
    cat(sprintf("  %-4s b1 %+.4f +- %.4f   b2 %+.4f +- %.4f   b1+b2 %+.4f +- %.4f (p=%.2g)   H_strict F(2,%d) = %.1f (p=%.2g)%s\n",
                meth, b["logP"], se["logP"], b["logM"], se["logM"], h1$est, h1$se, h1$p, n - 3, h2$F, h2$p,
                ifelse(is.na(lmb), "", sprintf("   lambda=%.3f", lmb))))
    add(sname, meth, "b1", b["logP"], se["logP"], NA, lmb, n)
    add(sname, meth, "b2", b["logM"], se["logM"], NA, lmb, n)
    add(sname, meth, "b1+b2", h1$est, h1$se, h1$p, lmb, n)
    add(sname, meth, "F_strict", h2$F, NA, h2$p, lmb, n)
  }
}
S <- align(sh); sname <- "shared species without bats"
cat(sprintf("\n==================== %s  n=%d ====================\n%-30s %-36s %s\n", sname, nrow(S$dat), "", "OLS", "PGLS"))
simple(sname, S, "delta(T AnAge)-delta(T second)", "pair", "logM")
simple(sname, S, "delta, T of AnAge", "logR", "logM")
simple(sname, S, "delta, T of the second", "logR2", "logM")
sink()
write.csv(do.call(rbind, RES), "paper3_upham_results.csv", row.names = FALSE)
