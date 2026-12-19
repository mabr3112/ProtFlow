Structure prediction with colabfold-cuda
========================================

Five ProtFlow runners use two executables from
`colabfold-cuda <https://github.com/sokrypton/colabfold-cuda>`_.
``ColabfoldCuda`` runs AlphaFold 2 with ``cf-af2``. ``Boltz2Cuda``,
``Chai1Cuda``, ``ProtenixV2Cuda`` and ``Mol1`` each select their own
checkpoint in ``cf-af3``. The general ``LocalFold`` runner remains available
if you want to pass a model name at runtime.

Install once
------------

On a machine with an NVIDIA GPU and the CUDA toolkit, follow the upstream
build instructions. For a fresh checkout the relevant targets are

.. code-block:: bash

    git clone --recurse-submodules https://github.com/sokrypton/colabfold-cuda
    cd colabfold-cuda
    bash build.sh af2 af3
    ./cf-af2 --help
    ./cf-af3 --help

Use ``protflow-check-config`` to find your active config and set the directory
containing the executables.

.. code-block:: python

    LOCALFOLD_DIR = "/path/to/colabfold-cuda"

Each runner checks only its own executable. You can also pass an absolute
``bin_path`` to its constructor. The first run may download weights to
``~/.cache/localfold``. Use ``weights_dir`` or the existing
``LOCALFOLD_WEIGHTS_DIR`` for a shared cache. Chai-1 also needs ESM2 weights.
Test CUDA library availability on the worker where predictions run.

If workers lack internet access or ``curl``, populate a shared cache on
a machine with download access. From the built checkout, run

.. code-block:: bash

    ./cpp/featurise/fetch-weights --weights-dir=/shared/localfold \
        model_1_ptm model_2_ptm boltz2 chai1 protenix2 mol1

Set ``LOCALFOLD_WEIGHTS_DIR`` to the same directory on the workers.
The example jobs below use only standard protein residues.

Prepare the example
-------------------

Run this block once in the directory where you will run the tutorials.
It creates a FASTA file for ubiquitin.

.. code-block:: python

    from pathlib import Path

    sequence = (
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQ"
        "LEDGRTLSDYNIQKESTLHLVLRLRGG"
    )
    Path("ubiquitin.fa").write_text(f">ubiquitin\n{sequence}\n")

The examples use a single local GPU. On Slurm, substitute a jobstarter
that requests one GPU for each task.

.. code-block:: python

    from protflow.jobstarters import SbatchArrayJobstarter

    gpu = SbatchArrayJobstarter(max_cores=2, gpus=1)

Inputs and results
------------------

- Pass FASTA, PDB or mmCIF paths in a list. For structure inputs the
  runner extracts sequences. Coordinates and ligands are omitted.
  Separate chains in a FASTA record with ``:``.
- To supply AlphaFold 3 jobs, pass ``Poses(["job.json"], ...)`` or
  set ``json_column`` to a column holding one job dictionary or file path
  per pose. A bare JSON filename passed to ``Poses`` can be interpreted as
  a saved score table.
- Single-sequence prediction is the default. ``msa_setting="server"`` or
  ``--search`` sends sequences to the ColabFold alignment server. Use these
  only for sequences you can share. An explicit ``--search-templates`` can
  also send sequences. Weight and CCD downloads are independent of search.
- ``options`` accepts the CUDA binary's flags. ``pose_options`` accepts a
  dataframe column name or a list of overrides. Matching options can share
  a batch. Use ``batch=False`` to run each job separately.
- A prefix such as ``fold`` creates ``fold_model``, ``fold_seed``,
  ``fold_sample``, ``fold_model_rank``, ``fold_ptm``, ``fold_mean_plddt`` and
  ``fold_ranking_score``. The winner has rank 1. Each pose gains one suffix
  such as ``_0001``. ``fold_input_json`` records the staged input.
- ``fold_confidences_location`` points to detailed confidence data.
  ``collect_confidences=True`` includes these arrays in the dataframe.
  ``fold_summary_confidences_location`` points to the smaller summary.
- Repeating a run from the original inputs under the same prefix reuses
  its scorefile. Use a fresh prefix or ``overwrite=True`` after changing
  inputs, options or selection limits. A fresh attempt preserves earlier
  structures.

Try :ref:`boltz-cuda`, :doc:`af2_cuda`, :doc:`chai1`, :doc:`protenix_v2`
or :doc:`mol1`.
