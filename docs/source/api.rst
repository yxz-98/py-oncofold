API reference
=============

Load data
---------

.. autosummary::
   :toctree: generated
   :nosignatures:

   oncofold.build_mutation
   oncofold.build_reference
   oncofold.adapters.MAFLoader
   oncofold.adapters.AtlasLoader
   oncofold.adapters.cache_atlas

Statistics
----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   oncofold.enrich
   oncofold.compare
   oncofold.Result
   oncofold.EnrichResult
   oncofold.CompareResult

Plots
-----

.. autosummary::
   :toctree: generated
   :nosignatures:

   oncofold.plot.lollipop
   oncofold.plot.prot3d
   oncofold.plot.volcano
   oncofold.plot.barplot
   oncofold.plot.multipanel

Structure loaders
-----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   oncofold.adapters.AlphaFoldLoader
   oncofold.adapters.PDBeLoader
   oncofold.adapters.PDBLoader
   oncofold.adapters.MMCIFLoader

ChimeraX
--------

.. autosummary::
   :toctree: generated
   :nosignatures:

   oncofold.adapters.render_chimerax
   oncofold.adapters.send_chimerax_cmds

External web services
---------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   oncofold.adapters.fetch_uniprot_accession
   oncofold.adapters.fetch_gene_name
   oncofold.adapters.fetch_protein_length
   oncofold.adapters.fetch_protein_sequence
   oncofold.adapters.fetch_interpro

Data models and interfaces
--------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   oncofold.Mutation
   oncofold.Reference
   oncofold.Structure
   oncofold.Exportable
   oncofold.MutationLoader
   oncofold.ReferenceLoader
   oncofold.StructureLoader
