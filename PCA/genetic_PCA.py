#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Filter SNP genotypes and perform genetic principal component analysis.

Manuscript: Epigenetic Basis of Rapid Freshwater Adaptation in
Threespine Stickleback (Vaccaro et al.).
AI disclosure: The original script was generated using ChatGPT (OpenAI),
as documented in Supplementary Table S4.

Input: Headerless TSV with three metadata columns followed by 36 diploid
    genotype columns in the order specified below. Bisulfite-sensitive
    SNPs must already be excluded. The first three columns contain
    chromosome, genomic position and variant ID.
Output: TSV of PC scores and sample metadata; SVG plot of PC1 and PC2.
Dependencies: Python 3, pandas, numpy, matplotlib, seaborn, scikit-learn.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

# Input and output paths. The input contains genotype calls that have
# already been filtered to exclude bisulfite-sensitive SNPs.
TSV_FILE = "genotypes_filtered.tsv"
SCORES_OUT = "genetic_PCA_scores.txt"
PLOT_OUT = "genetic_PCA_PC1_PC2.svg"
# Retain the first two principal components for visualization.
PCA_N_COMPONENTS = 2
# The order must match the genotype columns in the input file exactly.
sample_names = [
    "CH1_brain", "CH1_fin", "CH1_gill", "CH1_liver",
    "CH2_brain", "CH2_fin", "CH2_gill", "CH2_liver",
    "CH2_muscle", "LB1_brain", "LB1_fin", "LB1_gill",
    "LB1_liver", "LB2_brain", "LB2_fin", "LB2_gill",
    "LB2_liver", "LB2_muscle", "M1_brain", "M1_fin",
    "M1_gill", "M1_kidney", "M1_liver", "M2_brain",
    "M2_fin", "M2_gill", "M2_liver", "R1_brain",
    "R1_fin", "R1_gill", "R1_liver", "R2_brain",
    "R2_fin", "R2_gill", "R2_kidney", "R2_liver"
]


def parse_gt(gt):
    """Return two allele indices, or None for missing/malformed calls."""
    # Check for missing values represented internally by pandas.
    if pd.isna(gt):
        return None
    # Normalize phased (0|1) and unphased (0/1) diploid calls to the
    # same format because allele phase is not used in this PCA.
    fields = str(gt).strip().replace('|', '/').split('/')
    # Require exactly two allele fields, each a numeric index or a
    # missing-allele marker.
    if len(fields) != 2 or any(a != '.' and not a.isdigit() for a in fields):
        return None
    return fields


def is_biallelic_row(row):
    """Reject unsupported formats and complete calls outside allele indices 0/1.

    Partially missing calls are excluded later by the complete-call filter.
    """
    # Examine all tissue samples at one variant before retaining it.
    for gt in row:
        # Fully missing calls are handled by the complete-call filter below.
        if pd.isna(gt) or str(gt).strip() in {'.', './.', '.|.'}:
            continue
        # Reject malformed nonmissing genotype strings.
        alleles = parse_gt(gt)
        if alleles is None:
            return False
        # Defer partially missing calls to the complete-call filter.
        if '.' in alleles:
            continue
        # Index 0 represents the reference allele and index 1 the first
        # alternate allele. Higher indices indicate additional alleles.
        if any(a not in {'0', '1'} for a in alleles):
            return False
    return True


def gt_to_dosage(gt):
    """Encode homozygous reference, heterozygous and alternate as 0, 1, 2."""
    # Parse the two alleles before converting to a numeric value.
    alleles = parse_gt(gt)
    # Use NaN for calls that cannot be represented as a 0/1 dosage.
    if alleles is None or any(a not in {'0', '1'} for a in alleles):
        return np.nan
    # Count copies of the first alternate allele: 0/0 = 0,
    # 0/1 or 1/0 = 1, and 1/1 = 2.
    return float(sum(int(a) for a in alleles))


def main():
    # Read variants as rows and tissue genotype calls as columns.
    df = pd.read_csv(TSV_FILE, sep='\t', header=None, low_memory=False)
    # Exclude chromosome, genomic position and variant ID (columns 0-2).
    # The remaining columns contain the genotype calls.
    geno_df = df.iloc[:, 3:]
    # Check the number of genotype columns against the sample list.
    if geno_df.shape[1] != len(sample_names):
        raise ValueError('Expected {} genotype columns; found {}.'.format(
            len(sample_names), geno_df.shape[1]))
    # Prevent duplicate labels from obscuring sample identity.
    if len(set(sample_names)) != len(sample_names):
        raise ValueError('Sample identifiers must be unique.')

    # Check each SNP and keep those that pass the allele filter.
    keep_alleles = geno_df.apply(is_biallelic_row, axis=1)
    geno_bi = geno_df.loc[keep_alleles]
    print('Total variants:', len(df))
    print('Variants retained after allele filtering:', len(geno_bi))
    if geno_bi.empty:
        raise ValueError('No variants remain after allele filtering.')

    # Convert each genotype to alternate-allele dosage.
    # G has SNPs as rows and samples as columns.
    G = geno_bi.apply(lambda col: col.map(gt_to_dosage)).to_numpy(dtype=float)
    # Transpose so each row represents one tissue sample and each
    # column represents one SNP, which is the format required for PCA/
    X = G.T
    # Calculate the fraction of successfully encoded genotypes per sample
    # among variants that passed the observed-allele filter.
    call_rate = np.mean(~np.isnan(X), axis=1)

    # Require valid genotypes in every sample. No missing values are imputed.
    # Keep a SNP only if all 36 samples have finite numeric dosages.
    keep_call = np.all(np.isfinite(X), axis=0)
    X = X[:, keep_call]
    print('Complete-call variants:', X.shape[1])
    if X.shape[1] == 0:
        raise ValueError('No variants have complete genotype calls.')

    # Remove invariant SNPs, which provide no information for separating
    # samples and would otherwise cause division by zero during scaling.
    # Calculate the standard deviation of each SNP across the samples.
    # A standard deviation of zero means all samples have the same dosage.
    sd = np.std(X, axis=0, ddof=0)
    keep_var = sd > 0
    X = X[:, keep_var]
    # Keep the corresponding standard deviations in the same SNP order
    # for subsequent standardization.
    sd = sd[keep_var]
    print('Final variable SNPs used for PCA:', X.shape[1])
    # PCA needs at least as many samples and retained features as
    # the requested number of principal components.
    if min(X.shape) < PCA_N_COMPONENTS:
        raise ValueError('Too few samples or variable SNPs for the requested PCA.')

    # For each SNP, subtract its mean and divide by its standard deviation.
    # This puts SNPs on the same scale, with mean 0 and variance 1.
    # The standard deviation uses all samples (ddof=0)
    X_scaled = (X - np.mean(X, axis=0)) / sd

    # All 36 samples define the PCA axes.
    pca = PCA(n_components=PCA_N_COMPONENTS, random_state=1)
    # Estimate the principal axes from the standardized genotype matrix.
    pca.fit(X_scaled)
    # Calculate each sample's coordinates along the fitted axes.
    scores_all = pca.transform(X_scaled)
    # Report the fraction of total standardized genotype variance
    # explained by each retained principal component.
    print('Explained variance ratio:', pca.explained_variance_ratio_)

    # Store one row per sample, with its PC1 and PC2 coordinates.
    pc_df = pd.DataFrame(scores_all, columns=['PC1', 'PC2'])
    pc_df['Sample'] = sample_names
    # Extract the individual identifier (e.g., CH1 from CH1_brain).
    pc_df['Group'] = [s.split('_')[0] for s in sample_names]
    # All samples were used to fit PCA.
    pc_df['IsTraining'] = True
    # Attach the call-rate diagnostic from before complete-call filtering.
    pc_df['CallRate'] = call_rate
    # Map the population prefix of each individual ID to its full name.
    population_names = {'CH': 'Cheney', 'LB': 'Loberg', 'M': 'Morvro', 'R': 'Rabbit Slough'}
    # Remove the numeric individual suffix to obtain the population prefix.
    pc_df['Population'] = [population_names[s.rstrip('0123456789')] for s in pc_df['Group']]
    # Retain both Group and Individual as labels for the same fish.
    pc_df['Individual'] = pc_df['Group']
    # Extract the tissue name after the first underscore.
    pc_df['Tissue'] = [s.split('_', 1)[1] for s in sample_names]
    # Export scores and sample metadata as a tab-separated table.
    pc_df.to_csv(SCORES_OUT, sep='\t', index=False)

    # Color by individual fish and use tissue as the marker style.
    plt.figure(figsize=(10, 7))
    # Use one color per individual and one marker shape per tissue.
    # Samples from the same fish therefore share a color.
    sns.scatterplot(data=pc_df, x='PC1', y='PC2', hue='Individual',
                    style='Tissue', alpha=0.85)
    # Label each point with its full sample ID, slightly offset from
    # the plotted coordinates to improve readability.
    for _, row in pc_df.iterrows():
        plt.text(row['PC1'] + 0.1, row['PC2'] + 0.1, row['Sample'],
                 fontsize=8, alpha=0.8)
    # Include the percentage of total variance explained by each PC
    # directly in the axis labels.
    plt.xlabel('PC1 ({:.1%})'.format(pca.explained_variance_ratio_[0]))
    plt.ylabel('PC2 ({:.1%})'.format(pca.explained_variance_ratio_[1]))
    plt.title('Stickleback genotype PCA')
    # Place the legend outside the plotting area to reduce overlap.
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    # Save a vector-format figure suitable for further editing.
    # Include the external legend in the saved figure bounds.
    plt.savefig(PLOT_OUT, format='svg', dpi=300, bbox_inches='tight')
    # Display the plot after saving it.
    plt.show()
    print('Wrote:', SCORES_OUT, PLOT_OUT)


# Run the analysis when this script is executed directly.
if __name__ == '__main__':
    main()
