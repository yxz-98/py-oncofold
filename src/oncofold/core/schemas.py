"""Constants and schemas."""

import polars as pl

# `Reference` attributes
ENTRIES_COLUMNS = {"uniprot", "gene"}  # optional: "length"
COORDS_COLUMNS = {"uniprot", "aa_pos", "genome_pos"}  # optional: "aa_ref", "codon"
PROPS_COLUMNS = {"uniprot", "aa_pos", "state"}  # optional: "background_rate"


# `Mutation` attributes
MUTATION_COLUMNS = {
    "Hugo_Symbol",
    "Start_Position",
    "End_Position",
}  # optional: "HGVSp", "HGVSp_Short", "Variant_Classification"


# `Structure` attributes
ATOMS_SCHEMA = {
    "record": pl.String,
    "atom_name": pl.String,
    "res_name": pl.String,
    "chain": pl.String,
    "res_num": pl.Int64,
    "x": pl.Float64,
    "y": pl.Float64,
    "z": pl.Float64,
    "in_peptide": pl.Boolean,
}


# `Result` attributes
RESULTS_COLUMNS = {"uniprot", "gene"}
RESULTS_ENRICH_COLUMNS = RESULTS_COLUMNS | {
    "p_over_rest",
    "fdr_over_rest",
}  # present but may be empty: "p_over_bg", "fdr_over_bg", "fold_change", "log2fc"
RESULTS_COMPARE_COLUMNS = RESULTS_COLUMNS | {"fold_change", "log2fc", "p_value", "q_value"}
