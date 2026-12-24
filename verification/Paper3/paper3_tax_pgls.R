# =============================================================================
#  Paper 3 — scaling of longevity and metabolic rate in birds and mammals
#  Author:     Vasiliy Avdeev (independent researcher)
# =============================================================================
#
#  Copyright (c) 2026 Vasiliy Avdeev. Licensed under CC BY-NC-ND 4.0 -- see
#  LICENSE in the repository root, or https://creativecommons.org/licenses/by-nc-nd/4.0/
#  SPDX-License-Identifier: CC-BY-NC-ND-4.0
# =============================================================================
#  paper3_tax_pgls.R — Paper 3: phylogenetic control without an external tree.
#
#  For birds no phylogeny has been assembled in this project. Two controls are
#  possible from the AnAge taxonomy alone (no new data, no network):
#
#    1. PGLS on a taxonomic proxy tree (Order/Family/Genus/species, polytomies
#       resolved at random, Grafen branch lengths, Pagel's lambda by ML);
#       25 random resolutions show how much the arbitrary resolution matters;
#    2. a nested random-intercept model, log y ~ log M + (1 | Order/Family/Genus).
#
#  Quantities:
#    S        slope of log10(T_max * P / M) on log10 M  (= a + chi - 1 in OLS)
#    a, chi   slopes of log10 T_max and log10 P on log10 M
#    b1 + b2  from log10 T_max = c + b1 log10 P + b2 log10 M
#
#  The same is run for mammals, where PGLS on real trees is available
#  (paper3_pgls_trees.R), to see how close the proxy comes.
#
#  Requires: ape, nlme.   Usage: Rscript paper3_tax_pgls.R
#  Output:   paper3_tax_pgls.out.txt, paper3_tax_pgls_results.csv (next to this script)
# =============================================================================

suppressMessages({library(ape); library(nlme)})
options(width = 140)
set.seed(20261011)
NREP <- 25

args <- commandArgs(FALSE)
f <- sub("--file=", "", grep("--file=", args, value = TRUE))
if (length(f)) setwd(dirname(normalizePath(f)))
sink("paper3_tax_pgls.out.txt", split = TRUE)

load_set <- function(cls, drop_bats = FALSE) {
  d <- read.csv(file.path("..", "AnAge", "anage_data.csv"), sep = ";",
                fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = TRUE)
  d$M <- suppressWarnings(as.numeric(d$`Body.mass..g.`))
  d$T <- suppressWarnings(as.numeric(d$`Maximum.longevity..yrs.`))
  d$P <- suppressWarnings(as.numeric(d$`Metabolic.rate..W.`))
  d <- subset(d, Class == cls & !is.na(M) & !is.na(T) & !is.na(P) &
                 M > 0 & T > 0 & P > 0 & `Data.quality` != "low")
  if (drop_bats) d <- subset(d, Order != "Chiroptera")
  d$binom <- paste(d$Genus, d$Species)
  d <- d[!duplicated(d$binom), ]
  d$logM <- log10(d$M); d$logT <- log10(d$T); d$logP <- log10(d$P)
  d$logR <- d$logT + d$logP - d$logM
  d$Family[is.na(d$Family) | d$Family == ""] <- "unkFamily"
  d
}

build_tax <- function(d) {
  d$tipid <- gsub("[^A-Za-z0-9]+", "_", d$binom)
  fr <- data.frame(Order = factor(d$Order), Family = factor(d$Family),
                   Genus = factor(d$Genus), tipid = factor(d$tipid))
  tr <- as.phylo(~Order/Family/Genus/tipid, data = fr, collapse = FALSE)
  tr <- multi2di(tr)
  tr$edge.length <- NULL
  tr <- compute.brlen(tr, method = "Grafen")
  rownames(d) <- d$tipid
  d <- d[tr$tip.label, ]
  d$sp <- factor(rownames(d), levels = tr$tip.label)
  list(dat = d, tree = tr)
}

pgls <- function(fml, dat, tree) {
  for (start in c(0.9, 0.5, 0.1)) {
    m <- tryCatch(gls(fml, data = dat, method = "ML",
                      correlation = corPagel(start, phy = tree, form = ~sp, fixed = FALSE)),
                  error = function(e) NULL)
    if (!is.null(m)) return(m)
  }
  NULL
}

lam <- function(m) tryCatch(as.numeric(coef(m$modelStruct$corStruct, unconstrained = FALSE)[1]),
                            error = function(e) NA_real_)

slope_row <- function(m, term = "logM") {
  if (is.null(m)) return(c(est = NA, se = NA, p = NA, lambda = NA))
  tt <- summary(m)$tTable
  c(est = tt[term, "Value"], se = tt[term, "Std.Error"], p = tt[term, "p-value"], lambda = lam(m))
}

sum_row <- function(m) {
  if (is.null(m)) return(c(est = NA, se = NA, p = NA, lambda = NA))
  b <- coef(m); V <- vcov(m)
  w <- c(0, 1, 1); names(w) <- names(b)
  est <- sum(w * b); se <- sqrt(as.numeric(t(w) %*% V %*% w))
  df <- length(m$residuals) - length(b)
  c(est = est, se = se, p = 2 * pt(-abs(est / se), df), lambda = lam(m))
}

fmt <- function(r) sprintf("%+.4f +- %.4f  (p=%.1e)  lambda=%s", r["est"], r["se"], r["p"],
                           ifelse(is.na(r["lambda"]), "  n/a", sprintf("%.3f", r["lambda"])))

## results table for paper3_figures.py -----------------------------------------
RES <- list()
add <- function(dataset, method, quantity, est, se = NA, lambda = NA, n = NA, note = "") {
  RES[[length(RES) + 1]] <<- data.frame(dataset = dataset, method = method, quantity = quantity,
                                        estimate = as.numeric(est), se = as.numeric(se),
                                        lambda = as.numeric(lambda), n = n, note = note)
}

run_set <- function(label, d) {
  cat(sprintf("\n==================== %s  n=%d ====================\n", label, nrow(d)))
  cat(sprintf("  orders %d, families %d, genera %d\n",
              length(unique(d$Order)), length(unique(d$Family)), length(unique(d$Genus))))
  o <- lm(logR ~ logM, data = d)
  co <- summary(o)$coefficients["logM", ]
  cat(sprintf("  OLS  S        %+.4f +- %.4f  (p=%.1e)\n", co[1], co[2], co[4]))
  ds <- paste("AnAge", label)
  n <- nrow(d)

  ## 1. taxonomic proxy, first resolution in full
  S1 <- build_tax(d)
  cat("  PGLS on the taxonomic proxy (resolution 1):\n")
  rS <- slope_row(pgls(logR ~ logM, S1$dat, S1$tree));  cat("    S        ", fmt(rS), "\n")
  rA <- slope_row(pgls(logT ~ logM, S1$dat, S1$tree));  cat("    a        ", fmt(rA), "\n")
  rC <- slope_row(pgls(logP ~ logM, S1$dat, S1$tree));  cat("    chi      ", fmt(rC), "\n")
  rB <- sum_row(pgls(logT ~ logP + logM, S1$dat, S1$tree)); cat("    b1 + b2  ", fmt(rB), "\n")
  add(ds, "taxonomic proxy PGLS, resolution 1", "delta", rS["est"], rS["se"], rS["lambda"], n)
  add(ds, "taxonomic proxy PGLS, resolution 1", "a", rA["est"], rA["se"], rA["lambda"], n)
  add(ds, "taxonomic proxy PGLS, resolution 1", "chi", rC["est"], rC["se"], rC["lambda"], n)
  add(ds, "taxonomic proxy PGLS, resolution 1", "b1+b2", rB["est"], rB["se"], rB["lambda"], n)

  ## spread over random resolutions
  vS <- vSE <- vL <- vB <- numeric(0)
  for (i in seq_len(NREP)) {
    Si <- build_tax(d)
    r <- slope_row(pgls(logR ~ logM, Si$dat, Si$tree))
    q <- sum_row(pgls(logT ~ logP + logM, Si$dat, Si$tree))
    vS <- c(vS, r["est"]); vSE <- c(vSE, r["se"]); vL <- c(vL, r["lambda"]); vB <- c(vB, q["est"])
  }
  cat(sprintf("  over %d random resolutions:\n", length(vS)))
  cat(sprintf("    S        median %+.4f  range [%+.4f, %+.4f]  sd %.4f  median SE %.4f  median lambda %.3f\n",
              median(vS, na.rm = TRUE), min(vS, na.rm = TRUE), max(vS, na.rm = TRUE),
              sd(vS, na.rm = TRUE), median(vSE, na.rm = TRUE), median(vL, na.rm = TRUE)))
  cat(sprintf("    b1 + b2  median %+.4f  range [%+.4f, %+.4f]\n",
              median(vB, na.rm = TRUE), min(vB, na.rm = TRUE), max(vB, na.rm = TRUE)))
  add(ds, "taxonomic proxy PGLS, 25 resolutions", "delta median", median(vS, na.rm = TRUE),
      median(vSE, na.rm = TRUE), median(vL, na.rm = TRUE), n,
      sprintf("range %.4f to %.4f", min(vS, na.rm = TRUE), max(vS, na.rm = TRUE)))
  add(ds, "taxonomic proxy PGLS, 25 resolutions", "delta min", min(vS, na.rm = TRUE), NA, NA, n)
  add(ds, "taxonomic proxy PGLS, 25 resolutions", "delta max", max(vS, na.rm = TRUE), NA, NA, n)
  add(ds, "taxonomic proxy PGLS, 25 resolutions", "b1+b2 median", median(vB, na.rm = TRUE), NA, NA, n,
      sprintf("range %.4f to %.4f", min(vB, na.rm = TRUE), max(vB, na.rm = TRUE)))

  ## 2. nested random intercepts
  cat("  nested random intercepts (1 | Order/Family/Genus), ML:\n")
  for (resp in c("logR", "logT", "logP")) {
    m <- tryCatch(lme(as.formula(sprintf("%s ~ logM", resp)), random = ~1 | Order/Family/Genus,
                      data = d, method = "ML", control = lmeControl(opt = "optim", maxIter = 200)),
                  error = function(e) NULL)
    if (is.null(m)) { cat(sprintf("    %-5s did not converge\n", resp)); next }
    tt <- summary(m)$tTable
    vc <- suppressWarnings(as.numeric(VarCorr(m)[, "StdDev"]))
    cat(sprintf("    %-5s slope %+.4f +- %.4f  (p=%.1e)\n", resp, tt["logM", "Value"],
                tt["logM", "Std.Error"], tt["logM", "p-value"]))
    add(ds, "nested random intercepts", c(logR = "delta", logT = "a", logP = "chi")[[resp]],
        tt["logM", "Value"], tt["logM", "Std.Error"], NA, n, sprintf("p=%.2g", tt["logM", "p-value"]))
  }
  m2 <- tryCatch(lme(logT ~ logP + logM, random = ~1 | Order/Family/Genus, data = d, method = "ML",
                     control = lmeControl(opt = "optim", maxIter = 200)), error = function(e) NULL)
  if (!is.null(m2)) {
    b <- fixef(m2); V <- vcov(m2); w <- c(0, 1, 1)
    est <- sum(w * b); se <- sqrt(as.numeric(t(w) %*% V %*% w))
    cat(sprintf("    b1 + b2  %+.4f +- %.4f  (b1 %+.4f, b2 %+.4f)\n", est, se, b["logP"], b["logM"]))
    add(ds, "nested random intercepts", "b1+b2", est, se, NA, n,
        sprintf("b1 %.4f, b2 %.4f", b["logP"], b["logM"]))
  }
}

cat("Paper 3 — taxonomic phylogenetic control (AnAge Build 14; quality != low)\n")
cat(sprintf("R %s; ape %s; nlme %s; seed 20261011; %d random resolutions per set\n",
            paste(R.version$major, R.version$minor, sep = "."),
            as.character(packageVersion("ape")), as.character(packageVersion("nlme")), NREP))

run_set("Aves", load_set("Aves"))
run_set("Mammalia excl. Chiroptera", load_set("Mammalia", drop_bats = TRUE))
run_set("Mammalia", load_set("Mammalia"))

## class contrast under nested random intercepts (birds minus mammals excl. Chiroptera)
R0 <- do.call(rbind, RES)
pick <- function(ds, q) R0[R0$dataset == ds & R0$method == "nested random intercepts" & R0$quantity == q, ]
cat("\nBirds minus mammals (excl. Chiroptera), nested random intercepts (SE in quadrature):\n")
for (q in c("delta", "chi", "a")) {
  b <- pick("AnAge Aves", q); m <- pick("AnAge Mammalia excl. Chiroptera", q)
  cat(sprintf("  %-5s %+.4f +- %.4f\n", q, b$estimate - m$estimate, sqrt(b$se^2 + m$se^2)))
}

cat("\nPGLS on real trees for Mammalia excl. Chiroptera: paper3_pgls_trees.out.txt\n")
sink()
write.csv(do.call(rbind, RES), "paper3_tax_pgls_results.csv", row.names = FALSE)
