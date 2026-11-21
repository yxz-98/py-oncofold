"""OncoFold core model definitions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import overload, override
from warnings import warn
from weakref import ReferenceType

import polars as pl
from Bio.PDB.Atom import DisorderedAtom
from Bio.PDB.Polypeptide import PPBuilder
from Bio.PDB.Structure import Structure as BioStructure

from .helpers import _check_columns
from .schemas import (
    ATOMS_SCHEMA,
    COORDS_COLUMNS,
    ENTRIES_COLUMNS,
    MUTATION_COLUMNS,
    PROPS_COLUMNS,
    RESULTS_COMPARE_COLUMNS,
    RESULTS_ENRICH_COLUMNS,
)


@dataclass(frozen=True)
class Reference:
    """Reference data containing protein entries, coordinates, properties and structures.

    Attributes:
        entries: One row per protein with `uniprot`, `gene` and optional `length` columns.
        coords: One row per residue with `uniprot`, `aa_pos`, `genome_pos`
            and optional `aa_ref` and `codon` columns.
        props: One row per residue with `uniprot`, `aa_pos`, `state`
            and optional `background_rate` columns.
        structs: Structure source keyed by UniProt accession: a path, URL,
            UniProt accession or PDB ID. Plotting functions pass each value to
            `loader`; a PDB ID needs `PDBeLoader`. `None` or a missing
            entry passes the key's accession.
    """

    entries: pl.LazyFrame
    coords: pl.LazyFrame | None = None
    props: pl.LazyFrame | None = None
    structs: dict[str, Path | str | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check attributes."""
        _check_columns(ENTRIES_COLUMNS, self.entries)
        _check_columns(COORDS_COLUMNS, self.coords) if self.coords is not None else None
        _check_columns(PROPS_COLUMNS, self.props) if self.props is not None else None

    @overload
    def has(self, v: str) -> bool: ...

    @overload
    def has(self, v: list[str]) -> list[bool]: ...

    def has(self, v: str | list[str]) -> bool | list[bool]:
        """Check whether the given value(s) is present in the `entries`.

        Args:
            v: Value(s) to look up; either Hugo symbol or UniProt accession.

        Returns:
            A boolean or list per given value.
            `True` if the value is found in the `entries`, `False` otherwise.
        """
        if isinstance(v, str):
            is_str = True
            v = [v]
        else:
            is_str = False

        all_values = (
            self.entries.select(pl.concat([pl.col("gene"), pl.col("uniprot")]))
            .unique()
            .collect(engine="streaming")
            .to_series()
            .to_list()
        )

        masks = [i in all_values for i in v]

        return masks[0] if is_str else masks

    def span(self) -> pl.LazyFrame:
        """Get contiguous regions to highlight by state > 0.

        Returns:
            A `LazyFrame` with the start and end positions of regions to highlight
            with `uniprot`, `start` and `end` columns.
        """
        if self.props is None:
            raise ValueError("Properties data is required to get the span.")

        return (
            self.props.filter(pl.col("state") > 0)
            .sort("uniprot", "aa_pos")
            .with_columns(
                span=(pl.col("aa_pos").diff().over("uniprot") != 1).fill_null(True).cum_sum()
            )
            .group_by("uniprot", "span")
            .agg(start=pl.col("aa_pos").min(), end=pl.col("aa_pos").max())
            .drop("span")
            .sort("uniprot", "start")
        )

    def subset(self, v: str | list[str]) -> Reference:
        """Subset the `Reference` by given value(s).

        Args:
            v: Value(s) to subset by; either Hugo symbol or UniProt accession.

        Returns:
            A new `Reference` subset instance for given value(s).
            Values not in `entries` are ignored.
            No match returns an empty `Reference` instance.
        """
        if isinstance(v, str):
            v = [v]
        masks = self.has(v)
        v_exist = [x for x, m in zip(v, masks, strict=True) if m]

        maps = self.entries.select("gene", "uniprot").unique().collect(engine="streaming")
        uniprot = {
            x["uniprot"]
            for x in maps.iter_rows(named=True)
            if x["uniprot"] in v_exist or x["gene"] in v_exist
        }

        return Reference(
            self.entries.filter(pl.col("gene").is_in(v_exist) | pl.col("uniprot").is_in(v_exist)),
            (
                self.coords.filter(pl.col("uniprot").is_in(uniprot))
                if self.coords is not None
                else None
            ),
            self.props.filter(pl.col("uniprot").is_in(uniprot)) if self.props is not None else None,
            {key: value for key, value in self.structs.items() if key in uniprot},
        )


@dataclass(frozen=True)
class Mutation:
    """Mutation data containing Hugo symbol and label.

    Attributes:
        frame: One row per mutation: `Hugo_Symbol`, `Start_Position`, `End_Position`
            and optional `HGVSp`, `HGVSp_Short`, `Variant_Classification`
        sample_col: The column containing sample/donor unique identifiers.
        label: Optional label to assign to the mutation cohort.
        silent_classes: `Variant_Classification` values of synonymous SNVs,
            used when `HGVSp` and the atlas `codon` cannot tell.
    """

    frame: pl.LazyFrame
    sample_col: str = "Tumor_Sample_Barcode"
    label: str | None = None
    silent_classes: tuple[str, ...] | None = None

    _annotated: dict[int, tuple[ReferenceType, pl.LazyFrame]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Check attributes."""
        _check_columns(MUTATION_COLUMNS, self.frame)
        try:
            _check_columns([self.sample_col], self.frame)
        except ValueError:
            raise ValueError(
                f"Sample column '{self.sample_col}' not found. "
                "Provide a valid column via the `sample_col` argument."
            ) from None

        if self.label == "":
            raise ValueError("Provided label cannot be empty string.")

    def subset(self, v: str | list[str] | Reference, label: str | None = None) -> Mutation:
        """Subset the `Mutation` by given value(s).

        Args:
            v: Value(s) to subset by; accepts only Hugo symbol(s).
                Or a `Reference` instance to subset for reference protein(s).
            label: Label to assign to the `Mutation` subset instance.
                Defaults to the parent `Mutation` label.

        Returns:
            A new `Mutation` subset instance for given value(s).
            Values not in `frame` are ignored.
            No match returns an empty `Mutation` instance.
        """
        if isinstance(v, str):
            v = [v]
        elif isinstance(v, Reference):
            v = v.entries.select("gene").unique().collect(engine="streaming").to_series().to_list()

        return Mutation(
            self.frame.filter(pl.col("Hugo_Symbol").is_in(v)),
            sample_col=self.sample_col,
            label=self.label if label is None else label,
            silent_classes=self.silent_classes,
        )


class Structure(BioStructure):
    """Structure object of loaded structure file.

    Inherits from the Biopython `BioStructure` class, with additional attributes.

    Attributes:
        struct: Content of the structure file text.
        chain: Chain containing the protein.
        atoms: Atoms of the first model, one row per atom and one copy of each atom,
            built from the Biopython structure on each access:

            | record: "ATOM" or "HETATM", as in the file
            | atom_name: Atom name
            | res_name: Residue name
            | chain: Author chain ID
            | res_num: Author residue number
            | x, y, z: Coordinates in angstroms
            | in_peptide: True if part of a protein chain, modified amino acids included

            Column names and types follow `core.schemas.ATOMS_SCHEMA`.

        fmt: Format of the structure file in `struct` use by ChimeraX.
    """

    def __init__(self, id: str, struct: str, chain: str, fmt: str) -> None:
        """Initialize an empty structure with `id`; `adapters.parse_structure` fills it."""
        super().__init__(id)

        self.struct = struct
        self.chain = chain
        self.fmt = fmt

    @property
    def atoms(self) -> pl.DataFrame:
        """Build the atom table for the first model in a Biopython structure."""
        model = next(iter(self), [])
        rows = [
            (
                "ATOM" if residue.id[0] == " " else "HETATM",
                atom.get_name(),
                residue.get_resname(),
                chain.id,
                residue.id[1],
                *(float(str(v)) for v in atom.coord),  # Ensure rounding as in the structure file
                (chain.id, residue.id),
            )
            for chain in model
            for residue in chain
            for atom in residue
        ]

        # Keep the same selected alternate locations
        selected = [(a, a.get_altloc()) for a in self.get_atoms() if isinstance(a, DisorderedAtom)]

        # Identify residues within a peptide
        peptides = PPBuilder().build_peptides(model, aa_only=False) if rows else []
        in_peptides = {(r.get_parent().id, r.id) for peptide in peptides for r in peptide}
        rows = [(*row, residue in in_peptides) for *row, residue in rows]

        # Restore the selected alternate locations
        for atom, altloc in selected:
            atom.disordered_select(altloc)

        return pl.DataFrame(rows, schema=ATOMS_SCHEMA, orient="row")


class Exportable(ABC):
    """Base class for OncoFold exportable objects."""

    @abstractmethod
    def save(self, path: Path | str) -> None:
        """Save the object to a file.

        Args:
            path: Path to save the object to with extension.
        """
        ...


@dataclass(frozen=True)
class Result(Exportable):
    """Base class for OncoFold statistical results.

    Attributes:
        frame: A `DataFrame` containing the result.
    """

    frame: pl.DataFrame

    @abstractmethod
    def __post_init__(self) -> None:
        """Check attributes."""
        ...

    @abstractmethod
    def top(self, n: int = 10, by: str | None = None, descending: bool = False) -> pl.DataFrame:
        """Get top significant `n` rows ranked by given column.

        Args:
            n: Number of rows to return.
            by: Column to rank by.
            descending: Whether to sort in descending order.

        Returns:
            A `DataFrame` with the top significant `n` rows ranked by given column.
        """
        ...

    def save(self, path: Path | str) -> None:
        """Save the result to a CSV file.

        Args:
            path: Path to save the result to with extension.
        """
        self.frame.write_csv(path, include_header=True)


class EnrichResult(Result):
    """Enrichment result."""

    @override
    def __post_init__(self) -> None:
        _check_columns(RESULTS_ENRICH_COLUMNS, self.frame)
        if self.frame.is_empty():
            warn("No enrichment results found.", stacklevel=3)

    @override
    def top(self, n: int = 10, by: str | None = None, descending: bool = False) -> pl.DataFrame:
        if by is None:
            by = (
                "fdr_over_bg"
                if "fdr_over_bg" in self.frame.columns
                and self.frame["fdr_over_bg"].null_count() < self.frame.height
                else "fdr_over_rest"
            )

        return self.frame.sort(by, descending=descending, nulls_last=True).head(n)


class CompareResult(Result):
    """Comparison result."""

    @override
    def __post_init__(self) -> None:
        _check_columns(RESULTS_COMPARE_COLUMNS, self.frame)
        if self.frame.is_empty():
            warn("No comparison results found.", stacklevel=3)

    @override
    def top(self, n: int = 10, by: str | None = None, descending: bool = False) -> pl.DataFrame:
        return self.frame.sort(by or "q_value", descending=descending, nulls_last=True).head(n)
