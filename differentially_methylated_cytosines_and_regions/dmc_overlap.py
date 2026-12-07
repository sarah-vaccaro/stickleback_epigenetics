#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Test overlap among differentially methylated cytosine (DMC) sets.

Manuscript: Epigenetic Basis of Rapid Freshwater Adaptation in
Threespine Stickleback (Vaccaro et al.).
AI disclosure: The original script was generated using ChatGPT (OpenAI),
as documented in Supplementary Table S4.

Inputs: Six whitespace-delimited, headerless files for one tissue: three
    DMC sets and three corresponding sets of testable CpGs. The first two
    columns must be chromosome and CpG position, using identical coordinate
    conventions in all files. Additional columns are ignored.
Outputs: TSV summary, TSV of simulated overlaps, and four PNG histograms.
Dependencies: Python 3, matplotlib, and statsmodels.
Multiple testing: Benjamini-Hochberg correction across the four overlap
    tests within the tissue analyzed in this run.
"""
import random
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests

# Specify the six input files for a single tissue. Each tested-sites file
# contains all CpGs eligible for differential methylation testing in the
# corresponding population comparison, not only significant DMCs.
DMC1_FILE = 'RSCH_DMC.txt'
DMC2_FILE = 'RSLB_DMC.txt'
DMC3_FILE = 'RSM_DMC.txt'
TEST1_FILE = 'RSCH_tested_sites.txt'
TEST2_FILE = 'RSLB_tested_sites.txt'
TEST3_FILE = 'RSM_tested_sites.txt'

# Labels identify the three differential methylation comparisons:
# Rabbit Slough versus Cheney, Loberg, and Morvro, respectively.
LABELS = ('RS-CH', 'RS-LB', 'RS-M')
# Generate 1,000 random overlap counts per test to approximate the null
# distribution expected when DMC sets are independently sampled.
N_PERM = 1000
# Use a fixed seed to reproduce the random draws in the same Python environment.
RANDOM_SEED = 42
# All tables and histograms are saved here. Use a different directory
# for each tissue to avoid overwriting previous results.
OUT = Path('dmc_overlap_results')


def load_sites(fname):
    """Read unique chromosome-position identifiers from a coordinate file."""
    # Store each CpG as a unique chromosome-position pair. Identical
    # positions on different chromosomes represent different CpGs.
    sites = set()
    with open(fname) as f:
        for line_number, line in enumerate(f, 1):
            # Ignore empty lines. Each remaining row must begin with a
            # chromosome and an integer genomic position.
            if not line.strip():
                continue
            # Split on whitespace and use only the first two columns.
            fields = line.split()
            if len(fields) < 2:
                raise ValueError(f'{fname}:{line_number}: expected chromosome and position')
            chrom, pos = fields[:2]
            # Check that the position can be interpreted as an integer.
            # Keep its original text representation for matching across files.
            try:
                int(pos)
            except ValueError:
                raise ValueError(f'{fname}:{line_number}: position is not an integer: {pos!r}')
            # A set removes duplicate coordinates so each CpG is counted
            # only once within each population comparison.
            sites.add(f'{chrom}\t{pos}')
    return sites


def empirical_pvalue(sim_values, observed):
    """Calculate a one-sided empirical p-value with a plus-one correction."""
    # Count simulations with overlap at least as large as observed.
    # Adding one to both numerator and denominator prevents zero p-values.
    n_ge = sum(x >= observed for x in sim_values)
    # Test whether overlap is larger than expected by chance. With 1,000
    # simulations, the smallest p-value is 1/1001.
    return (n_ge + 1) / (len(sim_values) + 1)


def perm_test(set_a, set_b, universe, n_perm=10000, seed=42):
    """Compare observed pairwise overlap with randomly sampled CpG sets."""
    # Start a new random number generator with the same seed for each test.
    rng = random.Random(seed)
    # Sort the tested CpGs so the same seed gives the same draws across runs
    # in the same Python environment.
    universe_list = sorted(universe)
    # Record the number of unique DMCs remaining in each comparison after
    # restriction to the common set of testable CpGs.
    na, nb = len(set_a), len(set_b)
    # The intersection (&) contains sites significant in both comparisons.
    # Its size is the observed overlap to compare against the null distribution.
    obs = len(set_a & set_b)
    # Store one overlap count for each simulation. A CpG can appear in
    # different random sets or simulations, but not twice within one set.
    sims = []
    for _ in range(n_perm):
        # Randomly select two sets of CpGs from the shared background. Each
        # set has the same number of sites as its restricted DMC set. Sampling
        # is independent and without replacement within each set.
        ra = set(rng.sample(universe_list, na))
        rb = set(rng.sample(universe_list, nb))
        # Count the CpGs shared by the two randomly generated sets.
        sims.append(len(ra & rb))
    # Expected overlap is the mean of the simulated overlap counts.
    exp = sum(sims) / len(sims)
    # Compare the actual overlap with the simulated distribution to obtain
    # the upper-tail empirical p-value.
    p = empirical_pvalue(sims, obs)
    return obs, exp, p, sims


def perm_test_3way(set_a, set_b, set_c, universe, n_perm=10000, seed=42):
    """Compare observed three-way overlap with randomly sampled CpG sets."""
    # Initialize the random generator and sort the background as above.
    rng = random.Random(seed)
    universe_list = sorted(universe)
    # Count the DMCs in each of the three restricted sets.
    na, nb, nc = len(set_a), len(set_b), len(set_c)
    # Count sites significant in all three comparisons simultaneously.
    # Sites shared by only two comparisons do not contribute to this count.
    obs = len(set_a & set_b & set_c)
    # Store one overlap count per simulation. Sites cannot be repeated within
    # a single random set.

    sims = []
    for _ in range(n_perm):
        # Independently sample three sets from the same shared universe.
        # Count only CpGs present in all three simulated sets.
        ra = set(rng.sample(universe_list, na))
        rb = set(rng.sample(universe_list, nb))
        rc = set(rng.sample(universe_list, nc))
        # Store the number of sites present in all three random sets.
        sims.append(len(ra & rb & rc))
    exp = sum(sims) / len(sims)
    # Compare the actual overlap with the simulated distribution to obtain
    # the upper-tail empirical p-value.
    p = empirical_pvalue(sims, obs)
    return obs, exp, p, sims


def plot_hist(sim_values, observed, title, outfile):
    """Visualize the null distribution and the observed overlap."""
    plt.figure(figsize=(7, 5))
    # The histogram shows how frequently each range of overlap counts
    # occurs under the random-sampling null model.
    plt.hist(sim_values, bins=40, edgecolor='black')
    # Dashed line marks the actual overlap, rather than a simulated value.
    plt.axvline(observed, linestyle='--', linewidth=2)
    plt.xlabel('Simulated overlap')
    plt.ylabel('Frequency')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    # Close after saving so the script can run noninteractively on an HPC.
    plt.close()


def main():
    # Create the output directory if it does not already exist.
    OUT.mkdir(parents=True, exist_ok=True)
    if N_PERM < 1:
        raise ValueError('N_PERM must be positive')
    # Load significant DMCs and their corresponding tested-site backgrounds.
    # The files must refer to the same tissue and reference assembly.
    dmc1, dmc2, dmc3 = [load_sites(f) for f in (DMC1_FILE, DMC2_FILE, DMC3_FILE)]
    test1, test2, test3 = [load_sites(f) for f in (TEST1_FILE, TEST2_FILE, TEST3_FILE)]

    # A significant DMC should belong to its own comparison's tested set.
    # Fail explicitly if the inputs are inconsistent rather than silently
    # discarding potentially mismatched coordinates.
    for label, dmcs, tested in zip(LABELS, (dmc1, dmc2, dmc3), (test1, test2, test3)):
        if dmcs - tested:
            raise ValueError(f'{label}: {len(dmcs - tested)} DMCs absent from its tested-sites file')
        print(f'{label}: {len(dmcs)} original DMCs; {len(tested)} tested sites')

    # Find the CpGs tested in all comparisons involved in each overlap test.
    # For example, univ12 contains sites tested in both RS-CH and RS-LB. Each
    # pair can have a different background; univ123 contains sites tested in
    # all three.
    univ12 = test1 & test2
    univ13 = test1 & test3
    univ23 = test2 & test3
    univ123 = test1 & test2 & test3

    # Keep only DMCs found in the shared tested background before counting
    # overlap or choosing random set sizes. This gives the observed and
    # simulated sets the same eligible sites. Store the labels, background and
    # restricted DMC sets for each test.
    comparisons = [
        ('RSCH_RSLB', (LABELS[0], LABELS[1]), univ12, (dmc1 & univ12, dmc2 & univ12)),
        ('RSCH_RSM', (LABELS[0], LABELS[2]), univ13, (dmc1 & univ13, dmc3 & univ13)),
        ('RSLB_RSM', (LABELS[1], LABELS[2]), univ23, (dmc2 & univ23, dmc3 & univ23)),
        ('all3', LABELS, univ123, (dmc1 & univ123, dmc2 & univ123, dmc3 & univ123)),
    ]

    # Collect one summary row per test and one distribution row per replicate.
    summary = []
    distributions = []
    for name, labels, universe, dmcs in comparisons:
        label = ' & '.join(labels)
        # An empty shared universe cannot support a meaningful overlap test.
        if not universe:
            raise ValueError(f'{label}: shared tested universe is empty')
        print(f'\n{label}: shared universe = {len(universe)}')
        for pop_label, sites in zip(labels, dmcs):
            print(f'  {pop_label}: {len(sites)} restricted DMCs')
        # Run the same 1,000-permutation procedure for each overlap test.
        # Choose the pairwise or three-way function based on the number
        # of DMC sets.
        test = perm_test if len(dmcs) == 2 else perm_test_3way
        obs, exp, p, sims = test(*dmcs, universe, n_perm=N_PERM, seed=RANDOM_SEED)
        print(f'  observed = {obs}, expected = {exp:.2f}, p = {p:.6g}')
        # Save counts and p-values, including the actual sampling universe
        # and restricted set sizes used in each test.
        # Record the restricted DMC count for each participating comparison.
        # Leave the count blank for a comparison not involved in this test.
        counts = dict(zip(labels, map(len, dmcs)))
        summary.append([label, len(universe), *(counts.get(l, '') for l in LABELS), obs, exp, p, N_PERM, RANDOM_SEED])
        # Retain each simulated overlap with its test label and replicate
        # number so the null distribution can be inspected or replotted.
        distributions.extend((label, i, value) for i, value in enumerate(sims, 1))
        plot_hist(sims, obs, f'{label} overlap', OUT / f'perm_overlap_{name}.png')

    # Collect the original empirical p-values from all four overlap tests.
    # Apply Benjamini-Hochberg correction together, within this tissue,
    # to control the false discovery rate across the three pairwise tests
    # and the one three-way test. Keep the original p-values as well.
    p_values = [row[7] for row in summary]
    q_values = multipletests(p_values, method='fdr_bh')[1]

    # Append the adjusted p-value to each corresponding result row.
    # Print the raw and adjusted values together for easy comparison.
    print('\nMultiple-testing correction (Benjamini-Hochberg):')
    for row, q in zip(summary, q_values):
        row.insert(8, float(q))
        print(f'{row[0]}: p = {row[7]:.6g}, q = {q:.6g}')

    # Export numerical results.
    # The summary contains four rows (three pairwise tests and one three-way
    # test).
    with open(OUT / 'permutation_results.tsv', 'w', newline='') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(['comparison', 'universe_size', *LABELS, 'observed_overlap', 'expected_overlap', 'empirical_p', 'BH_FDR', 'n_perm', 'seed'])
        writer.writerows(summary)
    # Save all 4,000 simulated overlap counts when N_PERM is 1,000.
    with open(OUT / 'simulated_overlaps.tsv', 'w', newline='') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(['comparison', 'replicate', 'simulated_overlap'])
        writer.writerows(distributions)
    print('\nOutputs saved in', OUT.resolve())


# Run the workflow when this script is executed directly.
if __name__ == '__main__':
    main()
