# Architecture

## Layers

| Layer | Owns |
|---|---|
| `core` | Data models (`Mutation`, `Reference`, `Structure`, results) and the calculations. Imports no other layer. |
| `services` | Loader interfaces, `build_mutation`, `build_reference`, `enrich`, `compare`. |
| `plot` | `lollipop`, `prot3d`, `volcano`, `barplot`, `multipanel`. A service, kept as its own package. |
| `adapters` | Loaders and web clients: MAF, atlas, AlphaFold, PDBe, PDB and mmCIF files, UniProt, HGNC, InterPro, ChimeraX. |
| `cli` | The `oncofold` commands. |

## Design considerations

- **Domain-driven design.** The domain objects (`Mutation`, `Reference`, `Structure`, results)
  and their calculations live in `core`, which imports no other layer. `Mutation`,
  `Reference`, and the results are frozen dataclasses.
- **SOLID.** `services` defines the loader interfaces and `adapters` implements them (dependency
  inversion), so a new data source needs only a new loader (open/closed). Each interface has one
  abstract method, `__call__` (interface segregation), and any loader of an interface can be
  passed in (Liskov substitution). Each loader and web client has its own module (single
  responsibility).


## Layer details

- **`core`**: the data models, the annotation of mutations with protein positions, and the
  statistical tests.
- **`services`**: `build_mutation` and `build_reference` call a loader and return a domain
  object. `build_reference` automatically fills in missing identifiers from HGNC and UniProt.
- **`plot`**: each plot takes domain objects, draws into `ax=` or a new Matplotlib Axes, and
  returns it; `multipanel` returns the Figure. `prot3d` uses `AlphaFoldLoader` 
  unless `loader=` is specified.
- **`adapters`**: loaders return lazy polars frames, so large MAF files are filtered before they
  are read in full. Web lookups are retried. ChimeraX runs as a separate program; only
  `prot3d` needs it.
- **`cli`**: each command chooses the loaders and calls the same functions as the Python API.

## Loaders

Data enters OncoFold through loaders. `services` defines each loader
interface, and `adapters` implements it.

```text
services   defines     MutationLoader              (the interface)
adapters   implements  MAFLoader(MutationLoader)   (imports the interface)
you        pass one    build_mutation(MAFLoader(), "cohort.maf")
```

### Write a loader

A mutation loader returns one row per mutation with the GDC MAF column names:
`Hugo_Symbol`, `Start_Position`, `End_Position`, the sample column
(`Tumor_Sample_Barcode` by default), and optionally `HGVSp`, `HGVSp_Short`,
and `Variant_Classification`.

```python
import polars as pl

from oncofold import MutationLoader, build_mutation, build_reference, enrich
from oncofold.adapters import AtlasLoader


class CSVLoader(MutationLoader):
    """Read mutations from a CSV file that uses MAF column names."""

    def __call__(self, data):
        return pl.scan_csv(data)


mutation = build_mutation(CSVLoader(), "cohort.csv")
result = enrich(mutation, build_reference(AtlasLoader()))
```

Reference and structure loaders follow the same pattern with
`ReferenceLoader` and `StructureLoader`.
