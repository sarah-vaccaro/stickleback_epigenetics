#!/usr/bin/env python2
# -*- coding: UTF-8 -*-
"""Scale gene bodies to 10,000 relative positions and summarize CpG methylation.

Manuscript: Epigenetic Basis of Rapid Freshwater Adaptation in
Threespine Stickleback (Vaccaro et al.).
AI disclosure: The original script was generated using ChatGPT (OpenAI),
as documented in Supplementary Table S4.

Inputs:
    Gene coordinates: tab-separated gene_id, chromosome, start, end,
        with an optional header. Coordinate order encodes strand:
        start <= end for positive strand, start > end for negative strand.
        Coordinates must be compatible with tabix fetch intervals.
    Methylation data: BGZF-compressed, tabix-indexed bedGraph, with genomic
        start in column 2 and methylation percentage in column 4.
    Run separately for each sample and gene expression category.
Output:
    CSV file with three columns:
    Relative_Position: position along the gene body (0 to 1).
    Average_Methylation: mean methylation of CpGs at that position.
    N_CpGs: number of CpG observations contributing to that mean.
    Positions without CpGs are left as missing values.
Dependencies: Python 2, pandas, numpy, pysam (Python 2-compatible versions).
"""

import pandas as pd
import numpy as np
import pysam
import multiprocessing as mp
from functools import partial

# Represent every gene body on the same relative coordinate grid.
# Index 0 corresponds to relative position 0 (transcription start),
# and index 9999 corresponds to relative position 1 (transcription end).
N_BINS = 10000


def process_gene_chunk(chunk_df, bedgraph_file):
    """Return per-position methylation sums and CpG counts for a group of genes."""
    # Open the indexed methylation file separately for each parallel process.
    # Tabix allows methylation records to be retrieved for specific genomic
    # intervals without loading the entire bedGraph file into memory.
    bedgraph_tabix = pysam.TabixFile(bedgraph_file)

    # Store the sum of methylation percentages and the number of
    # contributing CpGs at each relative gene body position.
    # Results from all parallel processes are combined before
    # calculating the average methylation at each position.
    bin_sums = np.zeros(N_BINS, dtype=np.float64)
    bin_counts = np.zeros(N_BINS, dtype=np.int64)

    # Process each gene in the current expression category subset.
    for _, row in chunk_df.iterrows():
        chrom = row['chromosome']
        start = int(row['start'])
        end = int(row['end'])

        # The input encodes strand through coordinate order, not a strand column.
        # Tabix requires ascending genomic coordinates regardless of strand.
        # Retain strand separately so negative-strand genes can be reversed.
        if start <= end:
            strand = '+'
            fetch_start = start
            fetch_end = end
        else:
            strand = '-'
            fetch_start = end
            fetch_end = start

        # Use the genomic interval length as the denominator for scaling.
        # Skip zero-length intervals to avoid division by zero.
        gene_length = fetch_end - fetch_start
        if gene_length <= 0:
            continue

        # Retrieve methylation records overlapping the gene body only.
        # If fetch raises ValueError, report the gene and skip it.
        try:
            cpg_sites = bedgraph_tabix.fetch(chrom, fetch_start, fetch_end)
        except ValueError, e:
            print "Error fetching data for gene {0}: {1}".format(row['gene_id'], e)
            continue

        for cpg_entry in cpg_sites:
            # bedGraph column 2 stores the genomic start position and
            # column 4 stores the methylation percentage (0-100).
            # Preserve the original behavior of skipping unparseable records.
            parts = cpg_entry.split('\t')
            try:
                cpg_genome_pos = int(parts[1])
                meth = float(parts[3])
            except:
                continue

            # Calculate how far the CpG is from the transcription start site.
            # For positive-strand genes, count from the smaller coordinate.
            # For negative-strand genes, count from the larger coordinate
            if strand == '+':
                offset = cpg_genome_pos - fetch_start
            else:
                offset = fetch_end - cpg_genome_pos

            # Exclude records whose start falls outside the gene body.
            if offset < 0 or offset > gene_length:
                continue

            # Divide the distance by gene length to get a relative position
            # between 0 and 1.
            # Assign the CpG to the nearest of the 10,000 positions by
            # multiplying by 9,999 and rounding to the nearest integer.
            # Only observed CpGs are used; no missing values are estimated.
            rel_pos = float(offset) / float(gene_length)
            bin_idx = int(round(rel_pos * (N_BINS - 1)))
            # Keep the index within the bounds of the output arrays.
            if bin_idx < 0:
                bin_idx = 0
            elif bin_idx >= N_BINS:
                bin_idx = N_BINS - 1

            # Add the CpG methylation percentage to the sum for this
            # position and increase its CpG count by one.
            bin_sums[bin_idx] += meth
            bin_counts[bin_idx] += 1

    # Close the methylation file and return the sums and CpG counts.
    bedgraph_tabix.close()
    return (bin_sums, bin_counts)


def main():
    # Set input and output filenames for the sample and expression category.
    gene_file = 'gene_body_positions.txt'
    bedgraph_file = 'sample.bedGraph.gz'
    output_file = 'gene_body_position_methylation_10000bins.csv'

    # Read a four-column, tab-delimited gene coordinate file containing
    # the genes belonging to one expression category.
    gene_df = pd.read_csv(
        gene_file,
        sep='\t',
        header=None,
        names=['gene_id', 'chromosome', 'start', 'end']
    )

    # Detect the optional header using the original checks for gene ID
    # and start-column labels. Otherwise retain the first row as data.
    if len(gene_df) > 0:
        first_gene = str(gene_df.loc[0, 'gene_id']).lower()
        first_start = str(gene_df.loc[0, 'start']).lower()
        if first_gene in ('gene', 'gene_id') or first_start == 'start':
            gene_df = gene_df.iloc[1:].reset_index(drop=True)

    # Convert coordinates to numeric values; nonnumeric values become NaN.
    # Remove rows lacking valid numeric coordinates.
    gene_df['start'] = pd.to_numeric(gene_df['start'], errors='coerce')
    gene_df['end'] = pd.to_numeric(gene_df['end'], errors='coerce')
    gene_df = gene_df.dropna(subset=['start', 'end'])
    gene_df['start'] = gene_df['start'].astype(int)
    gene_df['end'] = gene_df['end'].astype(int)

    # Report orientation counts as a sanity check on the input coordinate
    # ordering.
    n_pos = (gene_df['start'] <= gene_df['end']).sum()
    n_neg = (gene_df['start'] > gene_df['end']).sum()
    print("Plus strand:", n_pos)
    print("Minus strand:", n_neg)

    # Split the genes into smaller groups and process them at the same
    # time to speed up the analysis. The script uses all CPUs reported
    # by multiprocessing; check that this matches your HPC allocation.    
    num_chunks = mp.cpu_count()
    chunks = np.array_split(gene_df, num_chunks)
    pool = mp.Pool(num_chunks)
    try:
        results = pool.map(partial(process_gene_chunk, bedgraph_file=bedgraph_file), chunks)
    finally:
        pool.close()
        pool.join()

    # Add corresponding sums and counts from each parallel process. Combining sums
    # before division avoids giving chunks with unequal CpG counts equal weight.
    total_sums = np.zeros(N_BINS, dtype=np.float64)
    total_counts = np.zeros(N_BINS, dtype=np.int64)
    for (sums, counts) in results:
        total_sums += sums
        total_counts += counts

    # Calculate mean methylation at each relative position by dividing
    # the total methylation percentage sum by the total CpG count.
    # Positions with no observations remain NaN, not zero methylation.
    avg = np.empty(N_BINS, dtype=np.float64)
    avg[:] = np.nan
    nonzero = total_counts > 0
    avg[nonzero] = total_sums[nonzero] / total_counts[nonzero]
    # Generate the 10,000 equally spaced coordinates, from 0 to 1.
    rel_positions = np.linspace(0.0, 1.0, N_BINS)

    # Export the normalized coordinate, mean methylation percentage, and
    # number of contributing CpG observations for each grid position.
    result_df = pd.DataFrame({
        'Relative_Position': rel_positions,
        'Average_Methylation': avg,
        'N_CpGs': total_counts
    })
    result_df.to_csv(output_file, index=False)
    print "Wrote:", output_file


# Run the analysis only when executed directly.
if __name__ == "__main__":
    main()
