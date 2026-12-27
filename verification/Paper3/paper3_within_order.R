# =============================================================================
#  Paper 3 — scaling of longevity and metabolic rate in birds and mammals
#  Author:     Vasiliy Avdeev (independent researcher)
# =============================================================================
#
#  Copyright (c) 2026 Vasiliy Avdeev. Licensed under the MIT License -- see
#  LICENSE in this folder.
#  SPDX-License-Identifier: MIT
# =============================================================================
#  paper3_within_order.R — Paper 3: checks of the within-order estimates and of
#  the summaries over trees (Table S6e and the notes to Tables S2, S6c, S6d).
#
#  1. PGLS with an intercept for each order. Fixed effects of order remove the
#     differences in level between orders, but their standard errors treat the
#     species of one order as independent. Here the covariance of these species
#     is modelled on the trees: Pagel's lambda is profiled between 0 and 1 by
#     restricted maximum likelihood (REML), which takes account of the estimated intercepts;
#     maximum likelihood (ML) is printed next to it. The fits on the mammalian
#     trees are compared with nlme::gls.
#  2. The fits of Tables S2 and S6d whose lambda slightly exceeds 1, repeated
#     with lambda fixed at 1.
#  3. Birds: mean, median and range of the slopes over the 1,000 trees, from
#     paper3_birdtree_results.csv.
#  4. Birds: the defect with one intercept, with one for passerines and one for
#     the other birds, and with one for each order (OLS).
#
#  Trees and data: as in paper3_pgls_trees.R, paper3_upham.R and
#  paper3_birdtree.R. The bird trees are not in the repository; without the
#  file ../AnAge/p3_birdtree_hackett1000.tre the bird part of section 1 is
#  skipped and the table of results is not rewritten.
#
#  Requires: ape, nlme.   Usage: Rscript paper3_within_order.R   (about a minute)
#  Output:   paper3_within_order.out.txt, paper3_within_order_results.csv
# =============================================================================

suppressMessages({library(ape); library(nlme)})
options(width = 150)
args <- commandArgs(FALSE)
f <- sub("--file=", "", grep("--file=", args, value = TRUE))
if (length(f)) setwd(dirname(normalizePath(f)))
BIRDS <- file.path("..", "AnAge", "p3_birdtree_hackett1000.tre")
have_birds <- file.exists(BIRDS)
sink(if (have_birds) "paper3_within_order.out.txt" else tempfile(), split = TRUE)

## ---------------------------------------------------------------- data -----
num <- function(x) suppressWarnings(as.numeric(x))
letters_only <- function(x) tolower(gsub("[^A-Za-z]", "", x))
read <- function(...) read.csv(file.path("..", ...), sep = ";", fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE, check.names = TRUE)
logs <- function(x) {
  x$logM <- log10(x$M); x$logT <- log10(x$T); x$logP <- log10(x$P)
  x$logR <- x$logT + x$logP - x$logM
  x
}
d <- read("AnAge", "anage_data.csv")
d$M <- num(d$`Body.mass..g.`); d$T <- num(d$`Maximum.longevity..yrs.`); d$P <- num(d$`Metabolic.rate..W.`)
d <- logs(subset(d, !is.na(M) & !is.na(T) & !is.na(P) & M > 0 & T > 0 & P > 0 & `Data.quality` != "low"))
d$binom <- paste(d$Genus, d$Species); d$ord <- d$Order; d$key <- letters_only(d$binom)
birds <- subset(d, Class == "Aves"); birds$tip <- birds$binom
mam <- subset(d, Class == "Mammalia" & Order != "Chiroptera")

e <- read("Escala", "escala_data.csv")
e <- e[grepl("^MAMMAL", toupper(e$Class)) & !grepl("sapiens", e$Species, ignore.case = TRUE), ]
e$M <- 1000 * num(e$`M.kg.`); e$T <- num(e$`Tls_calc.yr.`); e$P <- num(e$`P.kJ.day.`) / 86.4
e <- logs(e); e$ord <- e$Class; e$key <- letters_only(e$Species)

## name tables of the two mammalian scripts
table_of <- function(file, name) {
  src <- readLines(file, encoding = "UTF-8")
  i <- grep(paste0("^", name, " <- c\\("), src); j <- i + which(grepl("^\\)", src[-seq_len(i)]))[1]
  eval(parse(text = sub(paste0("^", name, " <- "), "", paste(src[i:j], collapse = "\n"))))
}
MAP_ANAGE <- table_of("paper3_upham.R", "MAP_ANAGE")
MAP_SECOND <- table_of("paper3_upham.R", "MAP_SECOND"); names(MAP_SECOND) <- letters_only(names(MAP_SECOND))
e1 <- new.env(); load(file.path("..", "AnAge", "p4_pgls_cache.RData"), envir = e1)
e2 <- new.env(); load(file.path("..", "AnAge", "p4_datelife_tree.RData"), envir = e2)
otl <- setNames(rownames(e1$d2), paste(e1$d2$Genus, e1$d2$Species))
upham <- read.tree("p3_upham_dna_mcc_pruned.tre")
renamed <- function(x, map) ifelse(x %in% names(map), map[x], x)
mam_otl <- mam; mam_otl$tip <- renamed(mam$binom, otl)
mam_uph <- mam; mam_uph$tip <- renamed(mam$binom, MAP_ANAGE)
flat <- setNames(gsub("_", " ", upham$tip.label), letters_only(upham$tip.label))
e$tip <- ifelse(e$key %in% names(MAP_SECOND), MAP_SECOND[e$key], flat[e$key])
sh <- merge(mam_uph[, c("key", "tip", "ord", "logM", "logT")], data.frame(key = e$key, logT2 = e$logT), by = "key")
sh$pair <- sh$logT - sh$logT2

align <- function(tree, dat) {
  tree$tip.label <- gsub("_", " ", tree$tip.label)
  tree$edge.length[tree$edge.length <= 0] <- 1e-6
  tree <- keep.tip(tree, intersect(tree$tip.label, dat$tip))
  g <- dat[match(tree$tip.label, dat$tip), ]
  rownames(g) <- g$tip; g$sp <- factor(g$tip, levels = tree$tip.label); g$ord <- factor(g$ord)
  C <- vcv(tree)
  list(g = g, tree = tree, C = C / max(diag(C)))
}

## ------------------------------------------------------------- fitting -----
## GLS with the off-diagonal elements of the tree covariance C multiplied by lambda; slope on logM = column 2 of X
fit_at <- function(lambda, y, X, C, reml) {
  V <- lambda * C; diag(V) <- diag(C)
  U <- chol(V)
  yy <- backsolve(U, y, transpose = TRUE); XX <- backsolve(U, X, transpose = TRUE)
  q <- qr(XX); stopifnot(q$rank == ncol(X))
  b <- qr.coef(q, yy); rss <- sum((yy - XX %*% b)^2); n <- length(y); k <- ncol(X)
  inv <- chol2inv(qr.R(q)); o <- order(q$pivot); inv <- inv[o, o]
  logdet <- 2 * sum(log(diag(U)))
  ll <- if (reml) -0.5 * ((n - k) * log(rss / (n - k)) + logdet + 2 * sum(log(abs(diag(qr.R(q))))))
        else -0.5 * (n * log(rss / n) + logdet)
  list(ll = ll, est = b[2], se = sqrt(rss / (n - k) * inv[2, 2]), df = n - k, lambda = lambda)
}
profile <- function(y, X, C, reml) {
  f <- function(l) fit_at(l, y, X, C, reml)$ll
  g <- seq(0, 1, length.out = 9); v <- vapply(g, f, 0); i <- which.max(v)
  o <- optimize(f, c(g[max(1, i - 1)], g[min(9, i + 1)]), maximum = TRUE, tol = 1e-4)
  best <- c(o$maximum, 0, 1)[which.max(c(o$objective, v[1], v[9]))]
  fit_at(best, y, X, C, reml)
}
by_order <- function(g) model.matrix(~ logM + ord, g)
pval <- function(est, se, df) 2 * pt(-abs(est / se), df)

RES <- list()
add <- function(quantity, tree, n, method, est, se, p, lambda = NA)
  RES[[length(RES) + 1]] <<- data.frame(quantity = quantity, tree = tree, n = n, method = method, estimate = as.numeric(est),
                                        se = as.numeric(se), p = as.numeric(p), lambda = as.numeric(lambda))

cat("Paper 3 — within-order estimates with the phylogenetic covariance of species, and notes to the fits on trees\n")
cat(sprintf("R %s; ape %s; nlme %s\n", paste(R.version$major, R.version$minor, sep = "."),
            as.character(packageVersion("ape")), as.character(packageVersion("nlme"))))

## ------------------------------------------- 1. an intercept for each order -----
cat("\n1. An intercept for each order: without a tree (OLS) and with Pagel's lambda in [0, 1]\n")
cat(sprintf("%-34s %-24s %5s %6s   %-26s %-34s %s\n", "quantity", "tree", "n", "orders", "OLS", "PGLS, REML", "PGLS, ML"))
SETS <- list(
  list("delta, AnAge mammals without bats", "Open Tree of Life", align(e1$tr, mam_otl), "logR"),
  list("delta, AnAge mammals without bats", "dated tree", align(e2$dated, mam_otl), "logR"),
  list("delta, AnAge mammals without bats", "Upham et al. (2019)", align(upham, mam_uph), "logR"),
  list("delta, second compilation", "Upham et al. (2019)", align(upham, e[!is.na(e$tip), ]), "logR"),
  list("difference of defects, shared", "Upham et al. (2019)", align(upham, sh), "pair")
)
for (s in SETS) {
  g <- s[[3]]$g; y <- g[[s[[4]]]]; X <- by_order(g); n <- nrow(g)
  o <- fit_at(0, y, X, s[[3]]$C, FALSE)
  r <- profile(y, X, s[[3]]$C, TRUE); m <- profile(y, X, s[[3]]$C, FALSE)
  cat(sprintf("%-34s %-24s %5d %6d   %+.4f +- %.4f (p=%.1e) %+.4f +- %.4f (p=%.1e) l=%.3f  %+.4f +- %.4f l=%.3f\n", s[[1]], s[[2]], n, nlevels(g$ord),
              o$est, o$se, pval(o$est, o$se, o$df), r$est, r$se, pval(r$est, r$se, r$df), r$lambda, m$est, m$se, m$lambda))
  add(s[[1]], s[[2]], n, "OLS, order intercepts", o$est, o$se, pval(o$est, o$se, o$df))
  add(s[[1]], s[[2]], n, "PGLS, order intercepts, REML", r$est, r$se, pval(r$est, r$se, r$df), r$lambda)
  add(s[[1]], s[[2]], n, "PGLS, order intercepts, ML", m$est, m$se, pval(m$est, m$se, m$df), m$lambda)
  g$y <- y
  k <- gls(y ~ logM + ord, data = g, method = "REML", correlation = corPagel(r$lambda, phy = s[[3]]$tree, form = ~sp, fixed = FALSE))
  kt <- summary(k)$tTable["logM", ]
  stopifnot(abs(kt["Value"] - r$est) < 1e-3, abs(kt["Std.Error"] - r$se) < 1e-3)
}
cat("  the REML fits agree with nlme::gls to 0.001 in the slope and in its standard error\n")
if (have_birds) {
  trees <- read.tree(BIRDS); out <- vector("list", length(trees))
  for (i in seq_along(trees)) {
    S <- align(trees[[i]], birds); X <- by_order(S$g)
    r <- profile(S$g$logR, X, S$C, TRUE)
    out[[i]] <- c(r$est, r$se, r$lambda, r$df)
  }
  z <- do.call(rbind, out); m <- nrow(z)
  S <- align(trees[[1]], birds); o <- fit_at(0, S$g$logR, by_order(S$g), S$C, FALSE)
  se <- sqrt(mean(z[, 2]^2) + (1 + 1 / m) * var(z[, 1])); est <- mean(z[, 1])
  cat(sprintf("%-34s %-24s %5d %6d   %+.4f +- %.4f (p=%.2f)    %+.4f +- %.4f (p=%.2f) l=%.3f  (mean over trees, pooled SE; estimates %+.4f to %+.4f)\n",
              "delta, AnAge birds", sprintf("%d trees, Jetz et al.", m), nrow(S$g), nlevels(S$g$ord), o$est, o$se, pval(o$est, o$se, o$df),
              est, se, pval(est, se, z[1, 4]), median(z[, 3]), min(z[, 1]), max(z[, 1])))
  add("delta, AnAge birds", "1,000 trees of Jetz et al. (2012)", nrow(S$g), "OLS, order intercepts", o$est, o$se, pval(o$est, o$se, o$df))
  add("delta, AnAge birds", "1,000 trees of Jetz et al. (2012)", nrow(S$g), "PGLS, order intercepts, REML", est, se, pval(est, se, z[1, 4]), median(z[, 3]))
} else cat("  birds: skipped, the pruned trees are not in the repository (see paper3_birdtree_prune.R)\n")

## ------------------------------------------- 2. lambda slightly above 1 -----
cat("\n2. Fits whose lambda slightly exceeds 1, repeated with lambda fixed at 1 (ML)\n")
two <- function(g, C) {       # b1 + b2 and the F of the strict form with lambda = 1
  W <- solve(C); X <- cbind(1, g$logP, g$logM); y <- g$logT; n <- length(y)
  A <- solve(t(X) %*% W %*% X); b <- A %*% t(X) %*% W %*% y; r <- y - X %*% b
  V <- as.numeric(t(r) %*% W %*% r) / (n - 3) * A; v <- c(b[2] + 1, b[3] - 1)
  c(sum(b[2:3]), sqrt(sum(V[2:3, 2:3])), as.numeric(t(v) %*% solve(V[2:3, 2:3]) %*% v) / 2, b[2], sqrt(V[2, 2]))
}
S <- align(e2$dated, mam_otl[mam_otl$Data.quality == "high", ])
one <- fit_at(1, S$g$logR, model.matrix(~ logM, S$g), S$C, FALSE); w <- two(S$g, S$C)
cat(sprintf("  highest quality grade, dated tree, n=%d: delta %+.4f +- %.4f; b1+b2 %+.4f +- %.4f; F for the strict form %.1f\n", nrow(S$g), one$est, one$se, w[1], w[2], w[3]))
add("delta, highest quality grade", "dated tree", nrow(S$g), "PGLS, lambda = 1", one$est, one$se, pval(one$est, one$se, one$df), 1)
S <- align(upham, e[!is.na(e$tip), ])
one <- fit_at(1, S$g$logT, model.matrix(~ logM, S$g), S$C, FALSE); w <- two(S$g, S$C)
cat(sprintf("  second compilation, Upham et al. (2019), n=%d: a %+.4f +- %.4f; b1 %+.4f +- %.4f; b1+b2 %+.4f +- %.4f; F %.1f\n", nrow(S$g), one$est, one$se, w[4], w[5], w[1], w[2], w[3]))
add("a, second compilation", "Upham et al. (2019)", nrow(S$g), "PGLS, lambda = 1", one$est, one$se, pval(one$est, one$se, one$df), 1)

## ------------------------------------------- 3. mean and median over trees -----
cat("\n3. Birds, slopes over the trees of paper3_birdtree_results.csv: median, mean, range\n")
R <- read.csv("paper3_birdtree_results.csv", stringsAsFactors = FALSE)
R <- R[R$quantity != "F_strict", ]; worst <- 0
for (s in unique(R$subset)) for (q in unique(R$quantity)) {
  x <- R$estimate[R$subset == s & R$quantity == q]
  worst <- max(worst, abs(mean(x) - median(x)))
  cat(sprintf("  %-34s %-6s %5d trees  median %+.4f  mean %+.4f  from %+.4f to %+.4f\n", s, q, length(x), median(x), mean(x), min(x), max(x)))
}
cat(sprintf("  largest difference between mean and median: %.5f\n", worst))
stopifnot(worst < 0.001)

## ------------------------------------------- 4. the contrast of passerines -----
cat("\n4. Birds, OLS: the defect with one intercept, with two (passerines, other birds) and with one for each order\n")
birds$pas <- birds$Order == "Passeriformes"
h <- function(name, fml, g = birds) {
  x <- summary(lm(fml, data = g))$coefficients["logM", ]
  cat(sprintf("  %-46s %+.4f +- %.4f\n", name, x[1], x[2])); add("delta, AnAge birds", "none", nrow(g), paste("OLS,", name), x[1], x[2], x[4]); x[1]
}
a1 <- h("one intercept", logR ~ logM); a2 <- h("two intercepts", logR ~ logM + pas); a3 <- h("an intercept for each order", logR ~ logM + ord)
cat(sprintf("  share of the difference between the first and the third given by the contrast of passerines: %.2f\n", (a2 - a1) / (a3 - a1)))
invisible(h("other birds, an intercept for each order", logR ~ logM + ord, subset(birds, !pas)))
sink()
if (have_birds) write.csv(do.call(rbind, RES), "paper3_within_order_results.csv", row.names = FALSE)
