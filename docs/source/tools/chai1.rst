Chai-1 with Chai1Cuda
=====================

Follow :doc:`colabfold_cuda` to prepare the example FASTA. The first
Chai-1 prediction also loads ESM2, so make sure the worker has access
to both weight sets.

.. code-block:: python

    import json
    from pathlib import Path
    from protflow.jobstarters import LocalJobStarter
    from protflow.poses import Poses
    from protflow.tools import Chai1Cuda

    poses = Poses(["ubiquitin.fa"], work_dir="cuda_examples")
    runner = Chai1Cuda(jobstarter=LocalJobStarter(max_cores=1))
    poses = runner.run(poses, prefix="chai", options="--samples=2", seeds=[7])
    print(poses.df[["chai_model_rank", "chai_mean_plddt", "chai_ptm"]])

    best = poses.df.loc[poses.df["chai_model_rank"] == 1].iloc[0]
    confidence = json.loads(Path(best.chai_confidences_location).read_text())
    print(len(confidence["pae"]), "tokens")

The two rows correspond to samples from the same seed. The PAE matrix
is indexed by token. ``atom_plddts`` holds one value per atom.
Use ``return_top_n_models=1`` to keep only the best sample per seed.

Batching
--------

For several inputs, give ``Poses`` a list of FASTA paths. Jobs with
matching options share a batch by default. To change one input's settings
pass a list in the same order, for example
``pose_options=["--samples=2", "--samples=3"]`` for two inputs.
Chai-1 does not support ``--gpus``. Schedule separate GPU tasks for
independent batches.
