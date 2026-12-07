#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Test pairwise and three-way overlap among DMR sets by circular shifting.

Manuscript: Epigenetic Basis of Rapid Freshwater Adaptation in
Threespine Stickleback (Vaccaro et al.).
AI disclosure: The original script was generated using ChatGPT (OpenAI),
as documented in Supplementary Table S4.

Inputs: Three whitespace-delimited DMR files for one tissue, with chromosome,
    start and end in the first three columns; a two-column chromosome-size file
    from the same reference assembly.
Outputs: Shared three-way intervals, permutation results with raw and adjusted
    p-values, four histograms and a Venn diagram of exclusive coverage segments.
Dependencies: Python 3.9+, matplotlib, matplotlib-venn, statsmodels.
"""

import random
import matplotlib.pyplot as plt
from matplotlib_venn import venn3
from statsmodels.stats.multitest import multipletests

# Set the three input filenames for the same tissue and reference assembly.
# Run in a separate working directory for each tissue to avoid overwriting plots.
TISSUE = "liver"
FILE1 = "RSCH_DMR.txt"
FILE2 = "RSLB_DMR.txt"
FILE3 = "RSM_DMR.txt"

LABELS = ("RS/CH", "RS/LB", "RS/M")

CHROM_SIZES_FILE = "chrom_sizes.txt"

N_PERM = 1000
RANDOM_SEED = 42

OUTPUT_VENN = f"RS_CHLBM_{TISSUE}_DMR_overlap_venn.pdf"
OUTPUT_SHARED = f"RS_CHLBM_{TISSUE}_DMRs_shared_all_three.txt"
OUTPUT_PVALUES = f"RS_CHLBM_{TISSUE}_DMR_overlap_permutation_results.txt"

def load_dmrs(filename):
    """
    Load DMR coordinates.
    Expected format:
        chromosome    start    end
    Coordinates are treated as inclusive.
    Returns:
        [(chromosome, start, end), ...]
    """
    # Store each input interval as (chromosome, start, end). Coordinates
    # are inclusive; a region with identical endpoints spans one base.
    dmrs = []
    with open(filename) as infile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            # Read the required columns and ignore extra columns.
            fields = line.split()
            if len(fields) < 3:
                continue
            chrom = fields[0]
            try:
                # Convert coordinates to integers, including values written as decimals.
                # Skip rows with nonnumeric coordinates.
                start = int(float(fields[1]))
                end = int(float(fields[2]))
            except ValueError:
                # Skip header rows
                continue
            # Ensure coordinates are ordered by genomic position, not strand.
            if start > end:
                start, end = end, start
            dmrs.append((chrom, start, end))
    return dmrs

def load_chrom_sizes(filename):
    """
    Load chromosome sizes from a two-column file.
    Expected format:
        chromosome    length
    Example:
        chrI     29714595
        chrII    23752435
        chrIII   17815537
    """
    # Map each chromosome name to its length in base pairs. Names must
    # match the DMR files and lengths must come from the same assembly.
    chrom_sizes = {}
    with open(filename) as infile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            fields = line.split()
            if len(fields) < 2:
                continue
            chrom = fields[0]
            try:
                length = int(fields[1])
            except ValueError:
                continue
            chrom_sizes[chrom] = length
    return chrom_sizes

def chromosome_sort_key(chrom):
    """
    Sort Roman-numeral chromosomes in numerical order.
    """
    roman_values = {
        "I": 1,
        "II": 2,
        "III": 3,
        "IV": 4,
        "V": 5,
        "VI": 6,
        "VII": 7,
        "VIII": 8,
        "IX": 9,
        "X": 10,
        "XI": 11,
        "XII": 12,
        "XIII": 13,
        "XIV": 14,
        "XV": 15,
        "XVI": 16,
        "XVII": 17,
        "XVIII": 18,
        "XIX": 19,
        "XX": 20,
        "XXI": 21,
    }
    # Sort assembled chromosomes numerically rather than alphabetically;
    # other contigs follow in alphabetical order.
    chromosome_name = chrom.removeprefix("chr")
    if chromosome_name in roman_values:
        return (0, roman_values[chromosome_name])
    return (1, chromosome_name)

def create_overlap_segments(dmr_sets):
    """
    Divide the genome into non-overlapping segments and determine
    which of the three DMR sets cover each segment.

    Membership examples:
        (True, False, False) = FILE1 only
        (True, True, False)  = FILE1 + FILE2 only
        (True, True, True)   = all three
    """
    # Record interval starts (+1) and the base after each end (-1).
    # These markers show which sets cover the region between boundaries.
    # Track each chromosome separately.
    events_by_chrom = {}
    for set_index, dmrs in enumerate(dmr_sets):
        for chrom, start, end in dmrs:
            if chrom not in events_by_chrom:
                events_by_chrom[chrom] = {}
            events_by_chrom[chrom].setdefault(start, [0, 0, 0])
            events_by_chrom[chrom][start][set_index] += 1
            events_by_chrom[chrom].setdefault(end + 1, [0, 0, 0])
            events_by_chrom[chrom][end + 1][set_index] -= 1
    segments = []
    for chrom, events in events_by_chrom.items():
        # Scan interval boundaries in genomic order, rather than checking
        # every individual base in the chromosome.
        positions = sorted(events)
        # Track how many DMRs from each comparison cover the current interval.
        # Positive counts indicate coverage even when DMRs within a set overlap.
        active = [0, 0, 0]
        previous_position = None
        for position in positions:
            if (previous_position is not None and position > previous_position):
                # Convert coverage counts to presence/absence for the three comparisons.
                membership = tuple(count > 0 for count in active)
                if any(membership):
                    segment_start = previous_position
                    segment_end = position - 1
                    segments.append((chrom, segment_start, segment_end, membership))
            # Record the preceding region first, then update the coverage counts
            # for the next region.
            changes = events[position]
            for set_index in range(3):
                active[set_index] += changes[set_index]
            previous_position = position
    return segments

def merge_adjacent_segments(segments):
    """
    Merge adjacent segments with identical membership.
    """
    if not segments:
        return []
    segments = sorted(segments, key=lambda x: (chromosome_sort_key(x[0]), x[1], x[2]))
    # Combine neighboring regions if they are on the same chromosome
    # and covered by exactly the same DMR sets.
    merged = [segments[0]]
    for chrom, start, end, membership in segments[1:]:
        previous_chrom, previous_start, previous_end, previous_membership = merged[-1]
        if (
            chrom == previous_chrom
            and membership == previous_membership
            and start <= previous_end + 1
        ):
            merged[-1] = (
                previous_chrom,
                previous_start,
                max(previous_end, end),
                previous_membership
            )
        else:
            merged.append((chrom, start, end, membership))
    return merged

def shared_regions(dmr_sets):
    """
    Find regions covered by ALL supplied DMR sets.
    Can be used for:
        2-way overlaps
        3-way overlaps
    Returns merged regions:
        [(chrom, start, end), ...]
    """
    # Allow the same intersection algorithm to handle two or three sets.
    n_sets = len(dmr_sets)
    # Record interval starts (+1) and the base after each end (-1).
    # These markers show which sets cover the region between boundaries.
    # Track each chromosome separately.
    events_by_chrom = {}
    for set_index, dmrs in enumerate(dmr_sets):
        for chrom, start, end in dmrs:
            if chrom not in events_by_chrom:
                events_by_chrom[chrom] = {}
            if start not in events_by_chrom[chrom]:
                events_by_chrom[chrom][start] = [0] * n_sets
            events_by_chrom[chrom][start][set_index] += 1
            if end + 1 not in events_by_chrom[chrom]:
                events_by_chrom[chrom][end + 1] = [0] * n_sets
            events_by_chrom[chrom][end + 1][set_index] -= 1
    # Join neighboring shared regions so each continuous overlap is counted once.
    intersections = []
    for chrom, events in events_by_chrom.items():
        # Track coverage for each DMR set. A region is shared only if
        # all the sets being compared cover it.
        active = [0] * n_sets
        previous_position = None
        for position in sorted(events):
            if (
                previous_position is not None
                and position > previous_position
                and all(x > 0 for x in active)
            ):
                intersections.append((chrom, previous_position, position - 1))
            # Record the preceding region first, then update the coverage counts
            # for the next region.
            changes = events[position]
            for i in range(n_sets):
                active[i] += changes[i]
            previous_position = position
    intersections = sorted(intersections, key=lambda x: (chromosome_sort_key(x[0]), x[1], x[2]))
    merged = []
    for chrom, start, end in intersections:
        if not merged:
            merged.append((chrom, start, end))
        else:
            previous_chrom, previous_start, previous_end = merged[-1]
            if (chrom == previous_chrom and start <= previous_end + 1):
                merged[-1] = (previous_chrom, previous_start, max(previous_end, end))
            else:
                merged.append((chrom, start, end))
    return merged

def circular_shift_dmrs(dmrs, chrom_sizes, rng):
    """
    Randomly circularly shift DMRs within each chromosome.
    All DMRs on the same chromosome receive the same random shift.
    This preserves:
        - DMR length
        - number of DMRs
        - chromosome
        - spacing among DMRs
        - clustering of DMRs
    DMRs that wrap around the chromosome end are split into
    two pieces.
    """
    # Group DMRs by chromosome and keep their original input order
    # so the same random seed produces the same shifts.
    dmrs_by_chrom = {}
    for chrom, start, end in dmrs:
        dmrs_by_chrom.setdefault(chrom, []).append((start, end))
    shifted_dmrs = []
    for chrom, regions in dmrs_by_chrom.items():
        if chrom not in chrom_sizes:
            raise ValueError(f"{chrom} found in DMR file but not in " f"{CHROM_SIZES_FILE}")
        chrom_length = chrom_sizes[chrom]
        # Choose one random shift for all DMRs on this chromosome.
        # This preserves their spacing on a circular chromosome.
        shift = rng.randrange(chrom_length)
        for start, end in regions:
            # Calculate inclusive length, retaining the original number of bases.
            region_length = end - start + 1
            if region_length > chrom_length:
                raise ValueError(
                    f"DMR {chrom}:{start}-{end} is longer "
                    f"than chromosome length {chrom_length}."
                )
            # Convert original 1-based coordinate to 0-based
            new_start_0 = ((start - 1) + shift) % chrom_length
            # Calculate the new end using the original DMR length.
            new_end_0 = new_start_0 + region_length - 1
            if new_end_0 < chrom_length:
                # If the DMR fits within the chromosome, save it as one interval.
                shifted_dmrs.append((chrom, new_start_0 + 1, new_end_0 + 1))
            else:
                # If it extends past the chromosome end, split it into two intervals.
                shifted_dmrs.append((chrom, new_start_0 + 1, chrom_length))
                # Place the remaining part at the beginning of the chromosome.
                # Together, both pieces contain the original number of bases.
                wrapped_end = new_end_0 % chrom_length
                shifted_dmrs.append((chrom, 1, wrapped_end + 1))
    return shifted_dmrs

def empirical_pvalue(sim_values, observed):
    """
    One-sided empirical p-value for enrichment.
    Tests whether observed overlap is greater than expected by chance.
    """
    # Count simulations with overlap equal to or greater than the actual
    # overlap. This tests for more overlap than expected by chance.
    n_ge = sum(x >= observed for x in sim_values)
    # Plus-one correction avoids zero Monte Carlo p-values.
    return (n_ge + 1) / (len(sim_values) + 1)

def permutation_test_pair(dmr_a, dmr_b, chrom_sizes, n_perm=1000, seed=42):
    observed_regions = shared_regions([dmr_a, dmr_b])
    # Count merged contiguous shared intervals, not original DMR IDs or bases.
    observed = len(observed_regions)
    # Initialize a local random generator for this overlap test; the
    # configured seeds make repeated runs reproducible for fixed inputs.
    rng = random.Random(seed)
    # Store one shared-region count for each random replicate.
    simulations = []
    # Independently shift each comparison, then recompute the same overlap
    # statistic used for the observed data in every replicate.
    for _ in range(n_perm):
        shuffled_a = circular_shift_dmrs(dmr_a, chrom_sizes, rng)
        shuffled_b = circular_shift_dmrs(dmr_b, chrom_sizes, rng)
        simulated_regions = shared_regions([shuffled_a, shuffled_b])
        simulations.append(len(simulated_regions))
    # Estimate expected overlap under the null as the mean of the
    # simulated counts, not the mean number of overlapping base pairs.
    expected = sum(simulations) / len(simulations)
    pvalue = empirical_pvalue(simulations, observed)
    # Divide actual overlap by expected overlap to calculate fold enrichment.
    # A simulated mean of zero does not prove that chance overlap is impossible.
    if expected > 0:
        fold_enrichment = observed / expected
    else:
        # If expected overlap is zero, report infinity for positive observed
        # overlap and NaN when observed overlap is also zero.
        fold_enrichment = float("inf") if observed > 0 else float("nan")
    return (observed, expected, fold_enrichment, pvalue, simulations)

def permutation_test_three(dmr_a, dmr_b, dmr_c, chrom_sizes, n_perm=1000, seed=42):
    observed_regions = shared_regions([dmr_a, dmr_b, dmr_c])
    # Count continuous shared regions, not original DMRs or shared bases.
    observed = len(observed_regions)
    # Initialize a local random generator for this overlap test; the
    # configured seeds make repeated runs reproducible for fixed inputs.
    rng = random.Random(seed)
    # Store one shared-region count for each random replicate.
    simulations = []
    # Randomly shift each DMR set separately and count their shared regions
    # using the same method as for the original DMRs.
    for _ in range(n_perm):
        shuffled_a = circular_shift_dmrs(dmr_a, chrom_sizes, rng)
        shuffled_b = circular_shift_dmrs(dmr_b, chrom_sizes, rng)
        shuffled_c = circular_shift_dmrs(dmr_c, chrom_sizes, rng)
        simulated_regions = shared_regions([shuffled_a, shuffled_b, shuffled_c])
        simulations.append(len(simulated_regions))
    # Estimate expected overlap under the null as the mean of the
    # simulated counts, not the mean number of overlapping base pairs.
    expected = sum(simulations) / len(simulations)
    pvalue = empirical_pvalue(simulations, observed)
    # Express observed overlap relative to the simulated mean. A zero
    # simulated mean does not prove the true null expectation is zero.
    if expected > 0:
        fold_enrichment = observed / expected
    else:
        # If expected overlap is zero, report infinity for positive observed
        # overlap and NaN when observed overlap is also zero.
        fold_enrichment = float("inf") if observed > 0 else float("nan")
    return (observed, expected, fold_enrichment, pvalue, simulations)

def plot_hist(sim_values, observed, title, outfile):
    plt.figure(figsize=(7, 5))
    # Use bins one count wide and include the observed overlap in the plot range.
    minimum = min(sim_values)
    maximum = max(max(sim_values), observed)
    bins = range(minimum, maximum + 2)
    plt.hist(sim_values, bins=bins, edgecolor="black")
    plt.axvline(observed, linestyle="--", linewidth=2, label=f"Observed = {observed}")
    plt.xlabel("Number of overlapping DMR regions")
    plt.ylabel("Permutation frequency")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches="tight")
    # Close the figure after saving to avoid interactive display on HPC.
    plt.close()

# Load all three comparisons for the selected tissue
dmr1 = load_dmrs(FILE1)
dmr2 = load_dmrs(FILE2)
dmr3 = load_dmrs(FILE3)

chrom_sizes = load_chrom_sizes(CHROM_SIZES_FILE)

print("Input DMR counts:")

print(f"{LABELS[0]}: {len(dmr1)}")

print(f"{LABELS[1]}: {len(dmr2)}")

print(f"{LABELS[2]}: {len(dmr3)}")

dmr_chromosomes = {chrom for dmrs in [dmr1, dmr2, dmr3] for chrom, start, end in dmrs}

missing_chromosomes = (dmr_chromosomes - set(chrom_sizes))

if missing_chromosomes:
    raise ValueError(
        "\nThe following chromosomes occur in the DMR files "
        "but are missing from chrom_sizes.txt:\n"
        + "\n".join(
            sorted(
                missing_chromosomes,
                key=chromosome_sort_key
            )
        )
    )

# Ensure coordinates follow the stated 1-based inclusive convention.
# Invalid intervals otherwise wrap silently during circular shifting.
for dmrs in (dmr1, dmr2, dmr3):
    for chrom, start, end in dmrs:
        if not (1 <= start <= end <= chrom_sizes[chrom]):
            raise ValueError(f"Invalid DMR interval: {chrom}:{start}-{end}")

segments = create_overlap_segments([dmr1, dmr2, dmr3])

segments = merge_adjacent_segments(segments)

dmr1_only = (True, False, False)

dmr2_only = (False, True, False)

dmr3_only = (False, False, True)

dmr1_dmr2 = (True, True, False)

dmr1_dmr3 = (True, False, True)

dmr2_dmr3 = (False, True, True)

all_three = (True, True, True)

# Count continuous regions covered by each exact combination of sets.
# One original DMR can contribute to more than one category.
membership_counts = {
    dmr1_only: 0,
    dmr2_only: 0,
    dmr3_only: 0,
    dmr1_dmr2: 0,
    dmr1_dmr3: 0,
    dmr2_dmr3: 0,
    all_three: 0,
}

# Count each merged segment once. These are segment counts, not
# original DMR counts, so the totals can differ.
for chrom, start, end, membership in segments:
    membership_counts[membership] += 1


# Pairwise overlaps also include regions shared with the third set.
# Unlike the Venn categories, these counts are not exclusive.
shared_12 = shared_regions([dmr1, dmr2])

shared_13 = shared_regions([dmr1, dmr3])

shared_23 = shared_regions([dmr2, dmr3])

shared_all_three = shared_regions([dmr1, dmr2, dmr3])

print("\nExclusive Venn-region counts:")

print(f"{LABELS[0]} only: " f"{membership_counts[dmr1_only]}")

print(f"{LABELS[1]} only: " f"{membership_counts[dmr2_only]}")

print(f"{LABELS[2]} only: " f"{membership_counts[dmr3_only]}")

print(f"{LABELS[0]} + {LABELS[1]} only: " f"{membership_counts[dmr1_dmr2]}")

print(f"{LABELS[0]} + {LABELS[2]} only: " f"{membership_counts[dmr1_dmr3]}")

print(f"{LABELS[1]} + {LABELS[2]} only: " f"{membership_counts[dmr2_dmr3]}")

print(f"{LABELS[0]} + {LABELS[1]} + {LABELS[2]}: " f"{membership_counts[all_three]}")


# Save only the coordinates shared by all three sets, not the full
# lengths of the original overlapping DMRs.
shared_all_three = sorted(shared_all_three, key=lambda x: (chromosome_sort_key(x[0]), x[1], x[2]))

with open(OUTPUT_SHARED, "w") as outfile:
    for chrom, start, end in shared_all_three:
        outfile.write(f"{chrom}\t{start}\t{end}\n")

print(f"\nSaved {len(shared_all_three)} " f"three-way overlapping regions to:")

print(OUTPUT_SHARED)


# Run a separate set of simulations for each of the four overlap tests.
# Shift each DMR set independently, using one shift per chromosome.
# DMRs can move anywhere on their chromosome, not just to tested CpGs.
print(f"\nRunning {N_PERM:,} permutations...")

# RS/CH vs RS/LB

obs12, exp12, fold12, p12, sim12 = (
    permutation_test_pair(
        dmr1,
        dmr2,
        chrom_sizes,
        n_perm=N_PERM,
        seed=RANDOM_SEED
    )
)

# RS/CH vs RS/M

obs13, exp13, fold13, p13, sim13 = (
    permutation_test_pair(
        dmr1,
        dmr3,
        chrom_sizes,
        n_perm=N_PERM,
        seed=RANDOM_SEED + 1
    )
)

# RS/LB vs RS/M

obs23, exp23, fold23, p23, sim23 = (
    permutation_test_pair(
        dmr2,
        dmr3,
        chrom_sizes,
        n_perm=N_PERM,
        seed=RANDOM_SEED + 2
    )
)

# All three comparisons

obs123, exp123, fold123, p123, sim123 = (
    permutation_test_three(
        dmr1,
        dmr2,
        dmr3,
        chrom_sizes,
        n_perm=N_PERM,
        seed=RANDOM_SEED + 3
    )
)

# Apply Benjamini-Hochberg correction to the four p-values for this tissue.
# Keep both raw and adjusted p-values.
q12, q13, q23, q123 = multipletests([p12, p13, p23, p123], method="fdr_bh")[1]


# Print permutation results.
print("\nDMR overlap permutation results:")

print(f"\n{LABELS[0]} ∩ {LABELS[1]}")

print(f"Observed overlapping regions : {obs12}")

print(f"Expected under null          : {exp12:.3f}")

print(f"Fold enrichment              : {fold12:.3f}x")

print(f"Empirical p-value            : {p12:.6g}")
print(f"BH-adjusted p-value          : {q12:.6g}")

print(f"\n{LABELS[0]} ∩ {LABELS[2]}")

print(f"Observed overlapping regions : {obs13}")

print(f"Expected under null          : {exp13:.3f}")

print(f"Fold enrichment              : {fold13:.3f}x")

print(f"Empirical p-value            : {p13:.6g}")
print(f"BH-adjusted p-value          : {q13:.6g}")

print(f"\n{LABELS[1]} ∩ {LABELS[2]}")

print(f"Observed overlapping regions : {obs23}")

print(f"Expected under null          : {exp23:.3f}")

print(f"Fold enrichment              : {fold23:.3f}x")

print(f"Empirical p-value            : {p23:.6g}")
print(f"BH-adjusted p-value          : {q23:.6g}")

print(f"\n{LABELS[0]} ∩ {LABELS[1]} ∩ {LABELS[2]}")

print(f"Observed overlapping regions : {obs123}")

print(f"Expected under null          : {exp123:.3f}")

print(f"Fold enrichment              : {fold123:.3f}x")

print(f"Empirical p-value            : {p123:.6g}")
print(f"BH-adjusted p-value          : {q123:.6g}")


# Write raw empirical p-values and BH-adjusted values for all four
# tests in this tissue.

with open(OUTPUT_PVALUES, "w") as outfile:
    outfile.write(
        "comparison\tobserved_overlap\texpected_overlap\t"
        "fold_enrichment\tempirical_pvalue\tBH_FDR\n"
    )
    outfile.write(
        f"{LABELS[0]}_vs_{LABELS[1]}\t"
        f"{obs12}\t"
        f"{exp12:.6f}\t"
        f"{fold12:.6f}\t"
        f"{p12:.8g}\t{q12:.8g}\n"
    )
    outfile.write(
        f"{LABELS[0]}_vs_{LABELS[2]}\t"
        f"{obs13}\t"
        f"{exp13:.6f}\t"
        f"{fold13:.6f}\t"
        f"{p13:.8g}\t{q13:.8g}\n"
    )
    outfile.write(
        f"{LABELS[1]}_vs_{LABELS[2]}\t"
        f"{obs23}\t"
        f"{exp23:.6f}\t"
        f"{fold23:.6f}\t"
        f"{p23:.8g}\t{q23:.8g}\n"
    )
    outfile.write(
        f"{LABELS[0]}_vs_{LABELS[1]}_vs_{LABELS[2]}\t"
        f"{obs123}\t"
        f"{exp123:.6f}\t"
        f"{fold123:.6f}\t"
        f"{p123:.8g}\t{q123:.8g}\n"
    )

print(f"\nSaved permutation results to:")

print(OUTPUT_PVALUES)

plot_hist(
    sim12,
    obs12,
    f"{LABELS[0]} ∩ {LABELS[1]} DMR overlap",
    "perm_DMR_overlap_RSCH_RSLB.png"
)

plot_hist(sim13, obs13, f"{LABELS[0]} ∩ {LABELS[2]} DMR overlap", "perm_DMR_overlap_RSCH_RSM.png")

plot_hist(sim23, obs23, f"{LABELS[1]} ∩ {LABELS[2]} DMR overlap", "perm_DMR_overlap_RSLB_RSM.png")

plot_hist(
    sim123,
    obs123,
    f"{LABELS[0]} ∩ {LABELS[1]} ∩ {LABELS[2]} DMR overlap",
    "perm_DMR_overlap_all3.png"
)


# Show counts of regions covered by each exact combination of DMR sets,
# not counts of original DMRs or shared bases.

# Order required by venn3 (1 = covered, 0 = not covered):
# 100, 010, 110, 001, 101, 011, 111

venn_subsets = (
    membership_counts[dmr1_only],
    membership_counts[dmr2_only],
    membership_counts[dmr1_dmr2],
    membership_counts[dmr3_only],
    membership_counts[dmr1_dmr3],
    membership_counts[dmr2_dmr3],
    membership_counts[all_three],
)

plt.figure(figsize=(7, 7))

venn3(subsets=venn_subsets, set_labels=LABELS)

plt.title(f"Overlap of RS/CH, RS/LB, RS/M {TISSUE.capitalize()} DMRs")

plt.tight_layout()

plt.savefig(OUTPUT_VENN, bbox_inches="tight")

# Close the figure after saving to avoid interactive display on HPC.
plt.close()

print("\nSaved Venn diagram to:")

print(OUTPUT_VENN)
