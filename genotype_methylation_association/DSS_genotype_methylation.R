#!/usr/bin/env Rscript

# DSS tempopeak genotype-methylation analysis.
# Manuscript: Epigenetic Basis of Rapid Freshwater Adaptation in
# Threespine Stickleback (Vaccaro et al.).
# AI disclosure: Original code generated using ChatGPT (OpenAI), as documented
# in Supplementary Table S4.

# Input: One tissue, long-format TSV with region_id, chr, region_start,
# region_end, cpg_pos, sample, genotype, meth_count and coverage.
# Output: CpG-level TSV with genotype coefficients, Wald statistics, raw
# p-values, within-tempopeak FDR and tissue-wide BH-adjusted p-values.
# Dependencies: R, Bioconductor DSS and bsseq.

suppressPackageStartupMessages({
    library(DSS)
    library(bsseq)
})

# Configuration
INPUT_FILE <- "gill_DSS_input.tsv"
OUTPUT_FILE <- "gill_DSS_CpG_results.tsv"
FDR_CUTOFF <- 0.05
SMOOTHING <- FALSE

# Read input
dat <- read.table(INPUT_FILE, header=TRUE, sep="\t",
                  stringsAsFactors=FALSE, check.names=FALSE)
required <- c("region_id", "chr", "region_start", "region_end", "cpg_pos",
              "sample", "genotype", "meth_count", "coverage")
if (!all(required %in% names(dat))) {
    stop("Missing columns: ", paste(setdiff(required, names(dat)), collapse=", "))
}
# Each sample should have at most one observation per CpG within a tempopeak.
if (anyNA(dat[c("region_id", "chr", "cpg_pos", "sample")])) {
    stop("Missing region, chromosome, CpG position or sample identifier.")
}
if (anyDuplicated(dat[c("region_id", "chr", "cpg_pos", "sample")])) {
    stop("Duplicate sample-CpG observations within a tempopeak.")
}
# Read counts must be nonnegative integers; methylated reads cannot exceed coverage.
for (field in c("meth_count", "coverage")) {
    x <- dat[[field]]
    if (!is.numeric(x) || any(!is.na(x) & (!is.finite(x) | x < 0 | x != floor(x)))) {
        stop("Invalid count column: ", field)
    }
}
if (any(dat$meth_count > dat$coverage, na.rm=TRUE)) {
    stop("Methylated read counts exceed total coverage.")
}
regions <- unique(dat$region_id)
cat("Rows loaded:", nrow(dat), "\n")
cat("Tempopeaks to test:", length(regions), "\n")
all_results <- list()
counter <- 1

# Fit the model separately for each tempopeak
for (region_id in regions) {
    cat("\nTesting:", region_id, "\n")
    d <- dat[dat$region_id == region_id, ]

    # Put samples in the same order in the genotype and methylation data.
    samples <- sort(unique(d$sample))
    design <- unique(d[, c("sample", "genotype")])
    if (anyDuplicated(design$sample)) {
        stop("Conflicting genotype entries for a sample in ", region_id)
    }
    design <- design[match(samples, design$sample), , drop=FALSE]
    if (anyNA(design$genotype)) {
        cat("Skipping: missing genotype.\n")
        next
    }
    # Use 0, 1 or 2 freshwater alleles as a numeric predictor.
    # This estimates one effect for each additional freshwater allele.
    design$genotype <- suppressWarnings(as.numeric(design$genotype))
    if (anyNA(design$genotype) || any(!design$genotype %in% c(0, 1, 2))) {
        stop("Invalid genotype dosage in ", region_id)
    }
    # Skip tempopeaks where every sample has the same genotype.
    if (length(unique(design$genotype)) < 2) {
        cat("Skipping: no genotype variation.\n")
        next
    }
    rownames(design) <- design$sample

    # Create two tables: rows are CpGs and columns are samples.
    # M stores methylated reads; Cov stores total reads.
    positions <- sort(unique(d$cpg_pos))
    chromosome <- unique(d$chr)
    if (length(chromosome) != 1) {
        stop("Multiple chromosomes in ", region_id)
    }
    M <- matrix(NA_real_, nrow=length(positions), ncol=length(samples))
    Cov <- matrix(NA_real_, nrow=length(positions), ncol=length(samples))
    colnames(M) <- samples
    colnames(Cov) <- samples
    for (j in seq_along(samples)) {
        ds <- d[d$sample == samples[j], ]
        idx <- match(positions, ds$cpg_pos)
        M[, j] <- ds$meth_count[idx]
        Cov[, j] <- ds$coverage[idx]
    }

    # Retain CpGs with nonmissing counts in every sample present in this region.
    complete <- rowSums(is.na(M)) == 0 & rowSums(is.na(Cov)) == 0
    M <- M[complete, , drop=FALSE]
    Cov <- Cov[complete, , drop=FALSE]
    positions <- positions[complete]
    if (length(positions) == 0) {
        cat("Skipping: no complete CpGs.\n")
        next
    }

    # Store genomic locations, methylated read counts and total read counts.
    BSobj <- BSseq(chr=rep(chromosome, length(positions)), pos=positions,
                   M=M, Cov=Cov, sampleNames=samples)
    # Fit methylation as a function of genotype using DSS.
    # DSS uses a transformed methylation scale and accounts for extra variability.
    # Do not smooth methylation across neighboring CpGs.
    fit <- DMLfit.multiFactor(BSobj, design=design, formula=~genotype,
                              smoothing=SMOOTHING)
    # Test whether methylation is associated with freshwater allele dosage.
    test <- DMLtest.multiFactor(fit, coef="genotype")

    # Find the column containing the genotype effect.
    beta_matrix <- fit$fit$beta
    genotype_column <- which(colnames(fit$X) == "genotype")
    if (length(genotype_column) != 1) {
        stop("Could not identify genotype coefficient for ", region_id)
    }
    # Match each genotype effect to its CpG using chromosome and position.
    # This keeps coefficients and p-values paired correctly even if DSS reorders rows.
    fit_keys <- paste(as.character(GenomeInfoDb::seqnames(fit$gr)),
                      BiocGenerics::start(fit$gr), sep=":")
    test_keys <- paste(as.character(test$chr), test$pos, sep=":")
    idx <- match(test_keys, fit_keys)
    if (nrow(beta_matrix) != length(fit_keys) || anyNA(idx) || anyDuplicated(fit_keys)) {
        stop("Cannot align DSS coefficients to tested CpGs in ", region_id)
    }
    genotype_beta <- beta_matrix[idx, genotype_column]

    # Check that all rows for this tempopeak have the same start and end.
    region_start <- unique(d$region_start)
    region_end <- unique(d$region_end)
    if (length(region_start) != 1 || length(region_end) != 1 ||
        anyNA(c(region_start, region_end))) {
        stop("Inconsistent region boundaries in ", region_id)
    }
    # Save the results, including the FDR calculated by DSS within this tempopeak.
    result <- data.frame(
        region_id=region_id, chr=as.character(test$chr),
        region_start=region_start, region_end=region_end,
        cpg_pos=test$pos, n_samples=length(samples),
        genotype_coefficient=genotype_beta, test_statistic=test$stat,
        p_value=test$pvals, dss_region_fdr=test$fdrs,
        stringsAsFactors=FALSE
    )
    all_results[[counter]] <- result
    counter <- counter + 1
    cat("CpGs returned:", nrow(result), "\n")
}

# Combine results and correct for multiple testing
if (length(all_results) == 0) stop("No DSS results produced.")
res <- do.call(rbind, all_results)
rownames(res) <- NULL
# Combine p-values from all tempopeaks in this tissue and apply BH correction.
# Use this tissue-wide FDR to identify significant associations.
res$fdr_bh <- p.adjust(res$p_value, method="BH")

# Positive coefficients indicate increasing methylation with allele dosage;
# negative coefficients indicate decreasing methylation on the model scale.
res$direction <- ifelse(res$genotype_coefficient > 0, "positive",
                        ifelse(res$genotype_coefficient < 0, "negative", "zero"))
# Mark CpGs with tissue-wide FDR below 0.05.
res$significant_fdr <- res$fdr_bh < FDR_CUTOFF
# Sort by significance and save the full results table.
res <- res[order(res$fdr_bh, res$p_value), ]
write.table(res, OUTPUT_FILE, sep="\t", quote=FALSE, row.names=FALSE)

# Summary
# Count significant results only; keep missing results in the saved file.sig <- res[which(res$significant_fdr), , drop=FALSE]
cat("\nDSS complete\n")
cat("Total CpG-level results:", nrow(res), "\n")
cat("Missing p-values:", sum(is.na(res$p_value)), "\n")
cat("FDR <", FDR_CUTOFF, ":", nrow(sig), "\n")
cat("Positive:", sum(sig$direction == "positive", na.rm=TRUE), "\n")
cat("Negative:", sum(sig$direction == "negative", na.rm=TRUE), "\n")
cat("Saved:", OUTPUT_FILE, "\n")
