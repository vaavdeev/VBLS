# =============================================================================
#  Paper 3 — scaling of longevity and metabolic rate in birds and mammals
#  Author:     Vasiliy Avdeev (independent researcher)
# =============================================================================
#
#  Copyright (c) 2026 Vasiliy Avdeev. Licensed under the MIT License -- see
#  LICENSE in this folder.
#  SPDX-License-Identifier: MIT
# =============================================================================
#  paper3_pgls_trees.R — Paper 3: PGLS for mammals on two phylogenies.
#
#  Trees (cached; no network access is needed):
#    ../AnAge/p4_pgls_cache.RData     object `tr`: Open Tree of Life synthesis
#                                     topology for the sample, Grafen branch lengths
#    ../AnAge/p4_datelife_tree.RData  object `dated`: the same topology with node
#                                     ages from published chronograms (DateLife)
#  Data: ../AnAge/anage_data.csv — Mammalia excluding Chiroptera, data quality not
#  'low', body mass, maximum longevity and metabolic rate all present.
#
#  For each tree, ordinary least squares and PGLS (Pagel's lambda by maximum
#  likelihood; nlme::gls with ape::corPagel):
#    delta   slope of log10(T_max P / M) on log10 M   (= a + chi - 1 in OLS)
#    a, chi  slopes of log10 T_max and of log10 P on log10 M
#    b_PM    slope of log10 T_max on log10(P / M)
#    b1, b2  from log10 T_max = c + b1 log10 P + b2 log10 M, with Wald tests of
#            b1 + b2 = 0 (H_ratio) and of b1 = -1, b2 = +1 jointly (H_strict)
#  and the same for two data-quality strata, separately and together, on the dated tree.
#
#  Requires: ape, nlme.   Usage: Rscript paper3_pgls_trees.R
#  Output:   paper3_pgls_trees.out.txt, paper3_pgls_trees_results.csv
# =============================================================================

suppressMessages({library(ape); library(nlme)})
options(width = 140)

args <- commandArgs(FALSE)
f <- sub("--file=", "", grep("--file=", args, value = TRUE))
if (length(f)) setwd(dirname(normalizePath(f)))
sink("paper3_pgls_trees.out.txt", split = TRUE)

## ---------------------------------------------------------------- data -----
d <- read.csv(file.path("..", "AnAge", "anage_data.csv"), sep = ";",
              fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = TRUE)
d$M <- suppressWarnings(as.numeric(d$`Body.mass..g.`))
d$T <- suppressWarnings(as.numeric(d$`Maximum.longevity..yrs.`))
d$P <- suppressWarnings(as.numeric(d$`Metabolic.rate..W.`))
d <- subset(d, Class == "Mammalia" & Order != "Chiroptera" & !is.na(M) & !is.na(T) & !is.na(P) &
               M > 0 & T > 0 & P > 0 & `Data.quality` != "low")
d$binom <- paste(d$Genus, d$Species)
d <- d[!duplicated(d$binom), ]
rownames(d) <- d$binom
d$logM  <- log10(d$M)
d$logT  <- log10(d$T)
d$logP  <- log10(d$P)
d$logPM <- d$logP - d$logM
d$logR  <- d$logT + d$logP - d$logM

## --------------------------------------------------------------- trees -----
e1 <- new.env(); load(file.path("..", "AnAge", "p4_pgls_cache.RData"), envir = e1)
e2 <- new.env(); load(file.path("..", "AnAge", "p4_datelife_tree.RData"), envir = e2)

## Tip names follow the Open Tree of Life taxonomy; for ten species it differs from
## the AnAge binomial (e.g. Macropus rufus -> Osphranter rufus). The table that came
## with the tree (e1$d2) is used only as this name map; all values are read from
## anage_data.csv above.
nm <- setNames(rownames(e1$d2), paste(e1$d2$Genus, e1$d2$Species))
ren <- d$binom %in% names(nm) & nm[d$binom] != d$binom
rownames(d) <- ifelse(d$binom %in% names(nm), nm[d$binom], d$binom)
cat_ren <- sprintf("%s -> %s", d$binom[ren], rownames(d)[ren])

align <- function(tree, dat) {
  tree$tip.label <- gsub("_", " ", tree$tip.label)
  tree$edge.length[tree$edge.length <= 0] <- 1e-6
  keep <- intersect(tree$tip.label, rownames(dat))
  tree <- keep.tip(tree, keep)
  g <- dat[tree$tip.label, ]
  g$sp <- factor(rownames(g), levels = tree$tip.label)
  list(dat = g, tree = tree)
}

strict <- function(x) x[x$Data.quality == "acceptable" & x$Sample.size %in% c("medium", "large"), ]
high   <- function(x) x[x$Data.quality == "high", ]

SETS <- list(
  "Open Tree of Life"            = align(e1$tr, d),
  "dated"                        = align(e2$dated, d),
  "dated, acceptable & medium/large sample" = align(e2$dated, strict(d)),
  "dated, high quality"          = align(e2$dated, high(d)),
  "dated, both quality subsets"  = align(e2$dated, rbind(strict(d), high(d)))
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

## Wald test of L b = rhs from coef() and vcov(); F on (q, n - k) df
wald <- function(fit, L, rhs, n, k) {
  b <- coef(fit); V <- vcov(fit)
  L <- matrix(L, nrow = length(rhs), byrow = TRUE)
  dv <- as.vector(L %*% b - rhs)
  M <- L %*% V %*% t(L)
  q <- length(rhs)
  Fs <- as.vector(t(dv) %*% solve(M) %*% dv) / q
  list(est = dv, se = sqrt(diag(M)), F = Fs, q = q, p = pf(Fs, q, n - k, lower.tail = FALSE))
}

RES <- list()
add <- function(set, method, quantity, est, se = NA, p = NA, lambda = NA, n = NA) {
  RES[[length(RES) + 1]] <<- data.frame(tree = set, method = method, quantity = quantity,
                                        estimate = as.numeric(est), se = as.numeric(se),
                                        p = as.numeric(p), lambda = as.numeric(lambda), n = n)
}

TARGETS <- list(delta = c("logR", "logM"), a = c("logT", "logM"), chi = c("logP", "logM"),
                b_PM = c("logT", "logPM"))

cat("Paper 3 — PGLS for mammals (excluding Chiroptera) on two phylogenies\n")
cat(sprintf("R %s; ape %s; nlme %s\n", paste(R.version$major, R.version$minor, sep = "."),
            as.character(packageVersion("ape")), as.character(packageVersion("nlme"))))
cat(sprintf("species with data: %d\n", nrow(d)))
cat(sprintf("renamed to the tree taxonomy (%d): %s\n", length(cat_ren), paste(cat_ren, collapse = "; ")))

for (sname in names(SETS)) {
  S <- SETS[[sname]]; g <- S$dat; tr <- S$tree; n <- nrow(g)
  cat(sprintf("\n==================== %s  n=%d ====================\n", sname, n))
  if (sname == "dated") cat(sprintf("  root age %.1f Myr\n", max(node.depth.edgelength(tr))))
  cat(sprintf("%-8s %32s   %40s\n", "", "OLS", "PGLS"))
  for (q in names(TARGETS)) {
    fml <- as.formula(sprintf("%s ~ %s", TARGETS[[q]][1], TARGETS[[q]][2]))
    o <- summary(lm(fml, data = g))$coefficients[TARGETS[[q]][2], ]
    m <- pgls(fml, g, tr)
    if (is.null(m)) { pg <- c(NA, NA, NA) } else {
      tt <- summary(m)$tTable[TARGETS[[q]][2], ]; pg <- c(tt["Value"], tt["Std.Error"], tt["p-value"]) }
    cat(sprintf("%-8s %+.4f +- %.4f (p=%7.1e)   %+.4f +- %.4f (p=%7.1e) lambda=%.3f\n",
                q, o[1], o[2], o[4], pg[1], pg[2], pg[3], lam(m)))
    add(sname, "OLS", q, o[1], o[2], o[4], NA, n)
    add(sname, "PGLS", q, pg[1], pg[2], pg[3], lam(m), n)
  }
  ## two predictors
  fo <- lm(logT ~ logP + logM, data = g)
  fp <- pgls(logT ~ logP + logM, g, tr)
  for (meth in c("OLS", "PGLS")) {
    fit <- if (meth == "OLS") fo else fp
    if (is.null(fit)) { cat(sprintf("  %s two-predictor fit failed\n", meth)); next }
    b <- coef(fit); se <- sqrt(diag(vcov(fit)))
    h1 <- wald(fit, c(0, 1, 1), 0, n, 3)
    h2 <- wald(fit, c(0, 1, 0, 0, 0, 1), c(-1, 1), n, 3)
    lmb <- if (meth == "PGLS") lam(fit) else NA
    cat(sprintf("  %-4s b1 %+.4f +- %.4f   b2 %+.4f +- %.4f   b1+b2 %+.4f +- %.4f (p=%.2g)   H_strict F(2,%d) = %.1f (p=%.2g)%s\n",
                meth, b["logP"], se["logP"], b["logM"], se["logM"], h1$est, h1$se, h1$p,
                n - 3, h2$F, h2$p, ifelse(is.na(lmb), "", sprintf("   lambda=%.3f", lmb))))
    add(sname, meth, "b1", b["logP"], se["logP"], NA, lmb, n)
    add(sname, meth, "b2", b["logM"], se["logM"], NA, lmb, n)
    add(sname, meth, "b1+b2", h1$est, h1$se, h1$p, lmb, n)
    add(sname, meth, "F_strict", h2$F, NA, h2$p, lmb, n)
  }
}
sink()
write.csv(do.call(rbind, RES), "paper3_pgls_trees_results.csv", row.names = FALSE)
