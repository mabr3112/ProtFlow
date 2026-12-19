Mol-1 with Mol1
===============

Follow :doc:`colabfold_cuda` to install ``cf-af3`` and create the example
FASTA. ``Mol1`` accepts the same run arguments as ``Boltz2Cuda``. For a
single sequence, pass the FASTA poses to ``runner.run`` directly.

.. code-block:: python

    from protflow.jobstarters import LocalJobStarter
    from protflow.poses import Poses
    from protflow.tools import Mol1

    runner = Mol1(jobstarter=LocalJobStarter(max_cores=1))
    poses = Poses(["ubiquitin.fa"], work_dir="cuda_examples")
    poses = runner.run(poses, prefix="mol", options="--samples=2", seeds=[7])
    print(poses.df[["mol_model", "mol_model_rank", "mol_ptm", "poses"]])

The ``mol_model`` column identifies the ``mol1`` checkpoint. Rank 1 is
the best sample. Use ``output_format="pdb"`` if the next step requires PDB.

Reusing BoltzParams
-------------------

To predict two copies, start again with the original FASTA. Its chain
gets ID A. Add chain B using a dataframe column.

.. code-block:: python

    from pathlib import Path
    from protflow.tools import BoltzParams

    pair = Poses(["ubiquitin.fa"], work_dir="cuda_examples")
    pair.df["second_chain"] = Path("ubiquitin.fa").read_text().splitlines()[1]
    params = BoltzParams()
    params.add_protein(sequence="second_chain", id="B", poses_cols=["sequence"])
    pair = runner.run(pair, prefix="mol_pair", params=params, seeds=[7])
    print(pair.df[["mol_pair_input_json", "mol_pair_iptm", "poses"]])

Mol-1 accepts the entity and bond inputs described in :ref:`boltz-cuda`.
It does not support pocket or contact constraints. The runner checks these
before launching a job. Pass ``cf-af3`` flags through ``options`` and
``pose_options``. Stock Boltz YAML properties are unsupported.
