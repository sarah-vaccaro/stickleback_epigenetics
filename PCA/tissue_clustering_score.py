#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Calculate tissue clustering scores and compare tissues using paired tests.

Manuscript: Epigenetic Basis of Rapid Freshwater Adaptation in
Threespine Stickleback (Vaccaro et al.).
AI disclosure: The original script was generated using ChatGPT (OpenAI),
as documented in Supplementary Table S4.

Input: Tab-separated methylation PCA scores with a sample column and PC1-PC10.
Sample identifiers must encode individual and tissue (e.g., CH1_brain).
Expected study design: eight fish, each with brain, fin, gill and liver samples.
Output: Sample clustering scores, Friedman tests, pairwise Wilcoxon tests
with Benjamini-Hochberg correction, and five-PC clustering boxplots.
Dependencies: Python 3, numpy, pandas, matplotlib, scipy, statsmodels.

The primary analysis uses the first five PCs; analyses using the first two
and ten PCs assess sensitivity to the number of PCs.
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests

# Input scores must come from the same methylation PCA for all samples.
PCA_FILE = 'methylation_PCA_scores.txt'
# Restrict the analysis to tissues represented in every individual.
TISSUES = ['brain', 'fin', 'gill', 'liver']
# Use five PCs for the primary analysis and two and ten for sensitivity tests.
PRIMARY_N_PCS = 5
PC_OPTIONS = [2, 5, 10]
# Fix the random seed for the horizontal jitter in the boxplot.
# The distance calculations and statistical tests do not use random sampling.
SEED = 1337
OUT = Path('tissue_clustering_results')
OUT.mkdir(parents=True, exist_ok=True)
COLORS = {'brain': '#E7C55B', 'fin': '#9293D5', 'gill': '#C77DAE', 'liver': '#80BE89'}
# Generate the six unique pairwise comparisons among the four tissues.
PAIRS = list(combinations(TISSUES, 2))


def parse_sample(sample):
    """Extract individual and tissue from a sample identifier."""
    # Remove surrounding quotes and trailing punctuation from sample labels.
    s = str(sample).strip().strip("'\"").rstrip(') ]')
    # Recognize tissue names at the end of each sample ID, including kidney
    # and muscle, which are excluded later.
    for tissue in ['brain', 'fin', 'gill', 'liver', 'kidney', 'muscle']:
        if s.lower().endswith(tissue):
            return s[:-len(tissue)].rstrip('_-. '), tissue
    return None, None


def infer_population(individual):
    """Identify the population from the individual ID prefix."""
    s = str(individual).upper()
    for prefix in ('CH', 'LB', 'M', 'R'):
        if s.startswith(prefix):
            return prefix
    raise ValueError(f'Cannot infer population for individual {individual!r}; edit infer_population().')


def load_data():
    """Read PCA coordinates and verify that each fish has four tissues."""
    df = pd.read_csv(PCA_FILE, sep='\t')
    df.columns = df.columns.str.strip()
    if 'sample' not in df.columns:
        raise ValueError('Input must contain a sample column')
    df['sample'] = df['sample'].astype(str).str.strip().str.strip("'\"")
    parsed = df['sample'].apply(parse_sample)
    df[['individual', 'tissue']] = pd.DataFrame(parsed.tolist(), index=df.index)
    # Exclude kidney, muscle and samples with unrecognized tissue labels.
    df = df[df.tissue.isin(TISSUES)].copy()
    if df.empty:
        raise ValueError('No recognized tissue samples; check sample names')
    df['population'] = df.individual.apply(infer_population)
    # Require all PC columns needed for the largest sensitivity analysis.
    pcs = [f'PC{i}' for i in range(1, max(PC_OPTIONS)+1)]
    if any(p not in df.columns for p in pcs):
        raise ValueError(f'Missing PC columns: {[p for p in pcs if p not in df.columns]}')
    # Convert PC columns to numbers; stop rather than silently discard
    # samples with missing or nonnumeric PCA coordinates.
    df[pcs] = df[pcs].apply(pd.to_numeric, errors='raise')
    if df[pcs].isna().any().any():
        raise ValueError('Missing PC values')
    # A matched design requires exactly one brain, fin, gill and liver per fish.
    design = pd.crosstab(df.individual, df.tissue).reindex(columns=TISSUES, fill_value=0)
    if not (design == 1).all().all():
        raise ValueError(f'Expected one of each tissue per fish:\n{design}')
    pop_per_fish = df.groupby('individual').population.nunique()
    if (pop_per_fish != 1).any():
        raise ValueError('An individual was assigned multiple populations')
    # Fix the tissue order so array indices correspond to the same tissue in every fish.
    df['tissue'] = pd.Categorical(df.tissue, categories=TISSUES, ordered=True)
    return df.sort_values(['individual', 'tissue']).reset_index(drop=True)


def score_matrix(coords):
    """Return clustering scores, within-fish distances and same-tissue distances.

    Input shape: (number of fish, four tissues, number of PCs).
    Each output has shape (number of fish, four tissues).
    """
    n, nt, d = coords.shape
    assert nt == 4 and n > 1
    # Compute all pairwise Euclidean distances in the selected PC space.
    # For 8 fish with 4 tissues each, this gives a 32 by 32 distance matrix.
    # Rearrange the matrix so distances can be looked up by fish and tissue.
    # Distances use PC scores directly, without rescaling individual PCs.
    dist = cdist(coords.reshape(-1, d), coords.reshape(-1, d)).reshape(n, 4, n, 4)
    # Extract distances between tissues within each fish. Exclude the
    # self-distance and divide by three to obtain the mean to other tissues.
    own = np.stack([dist[i, :, i, :] for i in range(n)])
    within = (own.sum(axis=2) - np.diagonal(own, axis1=1, axis2=2))/3
    # Extract distances between samples of the same tissue across fish.
    # Exclude the focal fish and divide by the number of other fish.
    # For example, compare CH1 brain with the brain of every other fish.
    # With eight fish, seven distances contribute to each mean.
    same = np.stack([dist[:, t, :, t] for t in range(4)], axis=1)
    cross = (same.sum(axis=2) - np.stack([same[i, :, i] for i in range(n)]))/(n-1)
    # Positive scores indicate that same-tissue samples across fish are
    # closer than different tissues from the focal fish, on average.
    return within-cross, within, cross


def observed_scores(df, n_pcs):
    """Compute a score for each observed fish and tissue combination."""
    fish = sorted(df.individual.unique())
    # Collect the selected PC scores for all four tissues from each fish.    coords = np.stack([df.loc[df.individual == f, [f'PC{i}' for i in range(1, n_pcs+1)]].to_numpy(float) for f in fish])
    scores, within, cross = score_matrix(coords)
    # Save the clustering score and both mean distances used to calculate it.    rows = []
    for i, f in enumerate(fish):
        for j, t in enumerate(TISSUES):
            rows.append({'individual': f, 'population': infer_population(f), 'tissue': t,
                         'n_pcs': n_pcs, 'distance_contrast': scores[i, j],
                         'mean_same_individual': within[i, j], 'mean_same_tissue': cross[i, j]})
    return pd.DataFrame(rows), fish, coords


def paired_tests(scores, n_pcs):
    """Compare tissue scores using matched, nonparametric statistical tests."""
    # Arrange scores with one row per fish and one column per tissue.
    # This keeps the tissue scores from the same fish matched for statistical tests.
    wide = scores.pivot(index='individual', columns='tissue', values='distance_contrast')[TISSUES]
    # Use the Friedman test to compare scores across all four tissues while matching by fish.
    stat, p = friedmanchisquare(*(wide[t].values for t in TISSUES))
    out = []
    for a, b in PAIRS:
        # For each fish, subtract the score of tissue b from the score of tissue a.
        differences = wide[a].to_numpy()-wide[b].to_numpy()
        # Use a two-sided Wilcoxon signed-rank test to compare paired tissue scores.
        # The test uses the ranks and signs of differences to test for a shift from zero.
        # SciPy chooses the method for calculating the p-value automatically.
        test = wilcoxon(differences, alternative='two-sided', method='auto')
        out.append({'n_pcs': n_pcs, 'comparison': f'{a}_vs_{b}',
                    'mean_difference': differences.mean(),
                    'median_difference': np.median(differences),
                    'wilcoxon_statistic': test.statistic, 'wilcoxon_p': test.pvalue})
    out = pd.DataFrame(out)
    # Apply Benjamini-Hochberg correction to the six pairwise p-values.
    # Do this separately for the 2-, 5- and 10-PC analyses.
    out['wilcoxon_BH_FDR'] = multipletests(out.wilcoxon_p, method='fdr_bh')[1]
    return {'n_pcs': n_pcs, 'friedman_statistic': stat, 'friedman_p': p}, out


def plot_primary(scores):
    """Plot primary tissue scores with one point per fish."""
    fig, ax = plt.subplots(figsize=(9, 7))
    vals = [scores.loc[scores.tissue == t, 'distance_contrast'].to_numpy() for t in TISSUES]
    # Show the median, quartiles and whiskers for each tissue.
    boxes = ax.boxplot(vals, labels=[t.capitalize() for t in TISSUES], showfliers=False,
                      patch_artist=True, widths=.55)
    for patch, t in zip(boxes['boxes'], TISSUES):
        patch.set_facecolor(COLORS[t]); patch.set_alpha(.4); patch.set_edgecolor('gray')
    # Add horizontal jitter to make individual observations easier to see.
    # Jitter changes only plotted x positions, not the clustering scores.
    rng = np.random.default_rng(SEED)
    for x, (t, y) in enumerate(zip(TISSUES, vals), 1):
        ax.scatter(rng.normal(x, .045, len(y)), y, color=COLORS[t], s=35,
                   edgecolor='white', linewidth=.5, zorder=3)
    ax.set_xlabel('Tissue'); ax.set_ylabel('Tissue clustering score')
    # Save both a raster image and a vector PDF.
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT/'tissue_clustering_boxplot.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT/'tissue_clustering_boxplot.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    # Load and validate the methylation PCA coordinates once, then reuse
    # the same individuals and tissues for all three PC selections.
    df = load_data()
    print('Fish per population:', df[['individual', 'population']].drop_duplicates().groupby('population').size().to_dict())
    all_scores = []
    all_tests = []
    all_omnibus = []

    # Recalculate Euclidean distances and tissue clustering scores from
    # PC1-PC2, PC1-PC5 and PC1-PC10 separately. Each set of PCs produces
    # its own Friedman test and six BH-corrected pairwise Wilcoxon tests.
    for n_pcs in PC_OPTIONS:
        print(f'Running tissue clustering analysis using {n_pcs} PCs...')
        scores, _, _ = observed_scores(df, n_pcs)
        omnibus, tests = paired_tests(scores, n_pcs)
        all_scores.append(scores)
        all_tests.append(tests)
        all_omnibus.append(omnibus)

        # Plot only the primary analysis described in the manuscript.
        # The two- and ten-PC analyses are retained in the output tables.
        if n_pcs == PRIMARY_N_PCS:
            plot_primary(scores)

    # Export the results for all PC selections. The n_pcs column identifies
    # the analysis; the per-sample table also includes the two mean distances
    # used to calculate each clustering score.
    pd.concat(all_scores).to_csv(OUT/'per_sample_scores.txt', sep='\t', index=False)
    pd.DataFrame(all_omnibus).to_csv(OUT/'friedman_results.txt', sep='\t', index=False)
    pd.concat(all_tests).to_csv(OUT/'pairwise_wilcoxon_results.txt', sep='\t', index=False)

    # Display the primary pairwise test results.
    print('\nPRIMARY 5-PC RESULTS:')
    print(pd.concat(all_tests).query('n_pcs == @PRIMARY_N_PCS').to_string(index=False))
    print('\nOutputs saved in', OUT.resolve())
    print('CAUTION: Paired tests do not fully account for shared cross-individual distances.')


# Run the analysis only when this script is executed directly.
if __name__ == '__main__':
    main()
