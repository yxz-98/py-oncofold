# Quickstart

This page shows, in short code examples, the steps to draw an extended lollipop plot
alongside the 3D structure of a protein, and the steps to run the statistics.
For command line usage, see [](cli.md).

## One protein from start to end

The example uses TP53 and saves both plots in one figure.
To test with your own data, change the path of the MAF file.
If you do not have one, a public MAF file ("MC3 Public MAF") is available on the [GDC MC3 page](https://gdc.cancer.gov/about-data/publications/mc3-2017).

```python
from functools import partial

from oncofold import build_mutation, build_reference, plot
from oncofold.adapters import AtlasLoader, MAFLoader

mutation = build_mutation(MAFLoader(), "your_maf.maf", genes="TP53")
reference = build_reference(AtlasLoader())

fig = plot.multipanel(
    "A;B",
    {
        "A": partial(plot.lollipop, mutation, reference, "TP53"),
        "B": partial(plot.prot3d, mutation, reference, "TP53"),
    },
    figsize=(10, 10),
)
fig.savefig("tp53.png", dpi=300, bbox_inches="tight")
```

## Statistics and plots

```python
import matplotlib.pyplot as plt

from oncofold import build_mutation, build_reference, compare, enrich, plot
from oncofold.adapters import AtlasLoader, MAFLoader

mutation = build_mutation(MAFLoader(), "your_maf.maf")
reference = build_reference(AtlasLoader())

result = enrich(mutation, reference)
print(result.top(10))
result.save("enrich.csv")

other = build_mutation(MAFLoader(), "other.maf")
comparison = compare(mutation, other, reference)
comparison.save("compare.csv")

plot.volcano(result)
plt.savefig("volcano.png")

plot.lollipop(mutation, reference, "PIK3CA")
plt.savefig("lollipop.png")

plot.prot3d(mutation, reference, "PIK3CA", mode="cloud")
plt.savefig("prot3d.png")
```

Each plot except `multipanel` opens a new Matplotlib figure, or draws into `ax=`
when given, so it can sit inside your own figure. See [](api.rst) for every parameter.
