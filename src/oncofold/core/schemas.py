"""Constants and schemas."""

# `Reference` attributes
ENTRIES_COLUMNS = {"uniprot", "gene"}  # optional: "length"
COORDS_COLUMNS = {"uniprot", "aa_pos", "nt_start", "nt_end"}  # optional: "aa_ref"
PROPS_COLUMNS = {"uniprot", "aa_pos", "state"}  # optional: "background_rate"


# `Mutation` attributes
MUTATION_COLUMNS = {
    "Hugo_Symbol",
    "Start_Position",
    "End_Position",
}  # optional: "HGVSp", "HGVSp_Short", "Variant_Classification"
