# OncoFold

OncoFold visualizes mutations in 3D with highlights of biological annotations. It provides 3D structure views and other visualizations that connect the linear sequence with the 3D structure, on predicted or experimental structures, with built-in or custom annotations. OncoFold produces publication-ready figures for interpreting mutations in 3D protein structures.

## Installation

OncoFold needs Python 3.13 or later.

```bash
pip install git+https://github.com/yxz-98/py-oncofold
# or
uv add git+https://github.com/yxz-98/py-oncofold
```

## External software and databases

OncoFold uses the software and databases below.

- [UCSF ChimeraX](https://www.cgl.ucsf.edu/chimerax/): renders the 3D protein structures. It is installed separately.
- [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk/): predicted structures.
- [PDBe](https://www.ebi.ac.uk/pdbe/): experimental structures.
- [InterPro](https://www.ebi.ac.uk/interpro/): protein domains.
- [HGNC](https://www.genenames.org/): gene identifiers.
- [UniProt](https://www.uniprot.org/): protein identifiers.

On Windows, the `bin` folder in the ChimeraX installation directory has to be added to the `PATH` environment variable for OncoFold to find ChimeraX.

OncoFold is not affiliated with, endorsed by, or associated with any of them. Each has its own license and terms of use. Users must obtain appropriate licenses separately. Using the databases requires an internet connection.

## Documentation

The quick start, the command line reference, and the API reference are at <https://yxz-98.github.io/py-oncofold>.

## License

BSD-3-Clause. See [LICENSE](LICENSE).
