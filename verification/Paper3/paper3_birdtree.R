# =============================================================================
#  Paper 3 — scaling of longevity and metabolic rate in birds and mammals
#  Author:     Vasiliy Avdeev (independent researcher)
# =============================================================================
#
#  Copyright (c) 2026 Vasiliy Avdeev. Licensed under the MIT License -- see
#  LICENSE in this folder.
#  SPDX-License-Identifier: MIT
# =============================================================================
#  paper3_birdtree.R — Paper 3: PGLS for birds over a distribution of published
#  phylogenies (Jetz et al. 2012; full trees, Hackett backbone).
#
#  Trees: ../AnAge/p3_birdtree_hackett1000.tre — 1,000 trees pruned to the 167
#  species of the sample by paper3_birdtree_prune.R (no network access needed).
#  Data:  ../AnAge/anage_data.csv — Aves, data quality not 'low', body mass,
#  maximum longevity and metabolic rate all present.
#
#  On every tree, PGLS with Pagel's lambda by maximum likelihood
#  (nlme::gls with ape::corPagel), as for mammals in paper3_pgls_trees.R:
#    delta   slope of log10(T_max P / M) on log10 M   (= a + chi - 1 in OLS)
#    a, chi  slopes of log10 T_max and of log10 P on log10 M
#    b_PM    slope of log10 T_max on log10(P / M)
#    b1, b2  from log10 T_max = c + b1 log10 P + b2 log10 M, with Wald tests of
#            b1 + b2 = 0 (H_ratio) and of b1 = -1, b2 = +1 jointly (H_strict)
#  Summary over trees: median and 2.5-97.5% quantiles of the estimate, median
#  lambda, share of trees with p < 0.05, and a pooled SE by Rubin's rules,
#  sqrt(mean(SE^2) + (1 + 1/m) var(estimates)), which adds the spread among
#  trees to the within-tree uncertainty.
#  Data-quality subsets (records of acceptable quality with medium or large
#  samples; records from the wild) are fitted on the first N_SUB trees.
#
#  Requires: ape, nlme.   Usage: Rscript paper3_birdtree.R [n_trees] [n_sub]
#  Output:   paper3_birdtree.out.txt, paper3_birdtree_results.csv (per tree),
#            paper3_birdtree_summary.csv
# =============================================================================

suppressMessages({library(ape); library(nlme)})
options(width = 140)
args <- commandArgs(FALSE)
f <- sub("--file=", "", grep("--file=", args, value = TRUE))
if (length(f)) setwd(dirname(normalizePath(f)))
targs <- as.integer(commandArgs(TRUE))
N_TREES <- if (length(targs) >= 1) targs[1] else 1000L
N_SUB   <- if (length(targs) >= 2) targs[2] else 100L
sink("paper3_birdtree.out.txt", split = TRUE)

## ---------------------------------------------------------------- data -----
d <- read.csv(file.path("..", "AnAge", "anage_data.csv"), sep = ";",
              fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = TRUE)
d$M <- suppressWarnings(as.numeric(d$`Body.mass..g.`))
d$T <- suppressWarnings(as.numeric(d$`Maximum.longevity..yrs.`))
d$P <- suppressWarnings(as.numeric(d$`Metabolic.rate..W.`))
d <- subset(d, Class == "Aves" & !is.na(M) & !is.na(T) & !is.na(P) &
               M > 0 & T > 0 & P > 0 & `Data.quality` != "low")
d$binom <- paste(d$Genus, d$Species)
d <- d[!duplicated(d$binom), ]
rownames(d) <- gsub(" ", "_", d$binom)
d$logM  <- log10(d$M)
d$logT  <- log10(d$T)
d$logP  <- log10(d$P)
d$logPM <- d$logP - d$logM
d$logR  <- d$logT + d$logP - d$logM

trees <- read.tree(file.path("..", "AnAge", "p3_birdtree_hackett1000.tre"))
N_TREES <- min(N_TREES, length(trees)); N_SUB <- min(N_SUB, N_TREES)

SUBSETS <- list(
  "all species"                         = function(x) x,
  "acceptable & medium/large sample"    = function(x) x[x$Data.quality == "acceptable" & x$Sample.size %in% c("medium", "large"), ],
  "records from the wild"               = function(x) x[x$Specimen.origin == "wild", ]
)

## ------------------------------------------------------------- fitting -----
pgls <- function(fml, dat, tree) {
  for (start in c(1, 0.5, 0.1)) {
    m <- tryCatch(gls(fml, data = dat, method = "ML",
                      correlation = corPagel(start, phy = tree, form = ~sp, fixed = FALSE)),
                  error = function(e) NULL)
    if (!is.null(m)) return(m)
  }
  NULL
}
lam <- function(m) if (is.null(m)) NA_real_ else
  tryCatch(as.numeric(coef(m$modelStruct$corStruct, unconstrained = FALSE)[1]), error = function(e) NA_real_)
wald <- function(fit, L, rhs, n, k) {
  b <- coef(fit); V <- vcov(fit)
  L <- matrix(L, nrow = length(rhs), byrow = TRUE)
  dv <- as.vector(L %*% b - rhs)
  M <- L %*% V %*% t(L)
  q <- length(rhs)
  Fs <- as.vector(t(dv) %*% solve(M) %*% dv) / q
  list(est = dv, se = sqrt(diag(M)), F = Fs, p = pf(Fs, q, n - k, lower.tail = FALSE))
}
TARGETS <- list(delta = c("logR", "logM"), a = c("logT", "logM"), chi = c("logP", "logM"),
                b_PM = c("logT", "logPM"))

fit_tree <- function(g, tr) {
  tr <- keep.tip(tr, rownames(g))
  tr$edge.length[tr$edge.length <= 0] <- 1e-6
  g <- g[tr$tip.label, ]
  g$sp <- factor(rownames(g), levels = tr$tip.label)
  n <- nrow(g); r <- list()
  for (q in names(TARGETS)) {
    m <- pgls(as.formula(sprintf("%s ~ %s", TARGETS[[q]][1], TARGETS[[q]][2])), g, tr)
    if (is.null(m)) { r[[q]] <- c(NA, NA, NA, NA); next }
    tt <- summary(m)$tTable[TARGETS[[q]][2], ]
    r[[q]] <- c(tt["Value"], tt["Std.Error"], tt["p-value"], lam(m))
  }
  fp <- pgls(logT ~ logP + logM, g, tr)
  if (is.null(fp)) {
    for (q in c("b1", "b2", "b1+b2", "F_strict")) r[[q]] <- c(NA, NA, NA, NA)
  } else {
    b <- coef(fp); se <- sqrt(diag(vcov(fp))); lm_ <- lam(fp)
    h1 <- wald(fp, c(0, 1, 1), 0, n, 3); h2 <- wald(fp, c(0, 1, 0, 0, 0, 1), c(-1, 1), n, 3)
    r[["b1"]] <- c(b["logP"], se["logP"], NA, lm_)
    r[["b2"]] <- c(b["logM"], se["logM"], NA, lm_)
    r[["b1+b2"]] <- c(h1$est, h1$se, h1$p, lm_)
    r[["F_strict"]] <- c(h2$F, NA, h2$p, lm_)
  }
  r
}

cat("Paper 3 — PGLS for birds over the BirdTree distribution (Jetz et al. 2012; full trees, Hackett backbone)\n")
cat(sprintf("R %s; ape %s; nlme %s\n", paste(R.version$major, R.version$minor, sep = "."),
            as.character(packageVersion("ape")), as.character(packageVersion("nlme"))))
cat(sprintf("species with data: %d; trees used: %d (subsets: first %d)\n", nrow(d), N_TREES, N_SUB))

RES <- list()
t0 <- Sys.time()
for (sname in names(SUBSETS)) {
  g0 <- SUBSETS[[sname]](d)
  nt <- if (sname == "all species") N_TREES else N_SUB
  for (i in seq_len(nt)) {
    r <- fit_tree(g0, trees[[i]])
    for (q in names(r)) RES[[length(RES) + 1]] <- data.frame(subset = sname, n = nrow(g0), tree = i, quantity = q,
      estimate = r[[q]][1], se = r[[q]][2], p = r[[q]][3], lambda = r[[q]][4])
    if (i == 1 && sname == "all species")
      cat(sprintf("  time for tree 1: %.1f s\n", as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    if (i %% 100 == 0) cat(sprintf("  %s: %d trees, %.0f s\n", sname, i, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  }
}
R <- do.call(rbind, RES)
write.csv(R, "paper3_birdtree_results.csv", row.names = FALSE)

## ------------------------------------------------------------- summary -----
cat("\nOLS on the same species (no tree):\n")
for (sname in names(SUBSETS)) {
  g0 <- SUBSETS[[sname]](d)
  o <- summary(lm(logR ~ logM, data = g0))$coefficients["logM", ]
  fo <- lm(logT ~ logP + logM, data = g0)
  h1 <- wald(fo, c(0, 1, 1), 0, nrow(g0), 3)
  cat(sprintf("  %-34s n=%3d  delta %+.4f +- %.4f   b1+b2 %+.4f +- %.4f (p=%.2g)\n",
              sname, nrow(g0), o[1], o[2], h1$est, h1$se, h1$p))
}
cat("\nPGLS over trees: median estimate [2.5%, 97.5% over trees]; pooled SE (Rubin); median lambda; share p<0.05\n")
SUM <- list()
for (sname in names(SUBSETS)) for (q in c("delta", "a", "chi", "b_PM", "b1", "b2", "b1+b2", "F_strict")) {
  x <- R[R$subset == sname & R$quantity == q & !is.na(R$estimate), ]
  m <- nrow(x); if (!m) next
  est <- x$estimate
  pooled <- if (all(is.na(x$se))) NA else sqrt(mean(x$se^2) + (1 + 1 / m) * var(est))
  qs <- quantile(est, c(0.025, 0.5, 0.975), names = FALSE)
  sh <- if (all(is.na(x$p))) NA else mean(x$p < 0.05)
  ml <- median(x$lambda, na.rm = TRUE)
  cat(sprintf("  %-34s %-9s %+.4f [%+.4f, %+.4f]  pooled SE %s  lambda %.3f  p<0.05 in %s of %d trees\n",
              sname, q, qs[2], qs[1], qs[3], ifelse(is.na(pooled), "   -  ", sprintf("%.4f", pooled)), ml,
              ifelse(is.na(sh), "-", sprintf("%.3f", sh)), m))
  SUM[[length(SUM) + 1]] <- data.frame(subset = sname, n = x$n[1], quantity = q, trees = m, median = qs[2],
    q025 = qs[1], q975 = qs[3], pooled_se = pooled, median_lambda = ml, share_p05 = sh)
}
write.csv(do.call(rbind, SUM), "paper3_birdtree_summary.csv", row.names = FALSE)
cat(sprintf("\ntotal time: %.0f s\n", as.numeric(difftime(Sys.time(), t0, units = "secs"))))
sink()
