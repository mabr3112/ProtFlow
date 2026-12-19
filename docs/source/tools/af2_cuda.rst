AlphaFold 2 with ColabfoldCuda
==============================

Start with the FASTA and setup in :doc:`colabfold_cuda`. Compare two
monomer checkpoints on one sequence.

.. code-block:: python

    from protflow.jobstarters import LocalJobStarter
    from protflow.poses import Poses
    from protflow.tools import ColabfoldCuda

    poses = Poses(["ubiquitin.fa"], work_dir="cuda_examples")
    runner = ColabfoldCuda(jobstarter=LocalJobStarter(max_cores=1))
    poses = runner.run(
        poses, prefix="af2", models=["model_1_ptm", "model_2_ptm"],
        seeds=[0], return_top_n_poses=None,
    )
    print(poses.df[["af2_model", "af2_seed", "af2_mean_plddt", "poses"]])

Each row points to a PDB file. By default ``return_top_n_poses=1`` keeps
the best result across all checkpoints and seeds for each input.
The monomer ranking score is mean pLDDT divided by 100. Multimer checkpoints
use 0.8 times ipTM plus 0.2 times pTM. Without ``models`` the runner picks
``model_1_ptm`` for one chain and ``model_1_multimer_v3`` for multiple chains.

Using an alignment
------------------

For a single-chain A3M, load the file directly. Its first record must
contain the uppercase, ungapped query. This example makes a query-only
alignment so you can test the file format locally.

.. code-block:: python

    from pathlib import Path

    Path("query.a3m").write_text(Path("ubiquitin.fa").read_text())
    aligned = Poses(["query.a3m"], work_dir="cuda_examples")
    aligned = runner.run(aligned, prefix="af2_local")
    print(aligned.df["af2_local_confidences_location"])

For multiple chains use a protein-only AF3 job with inline alignments or
provide one A3M per chain via ``options="--a3m=a.a3m,b.a3m"``.
``--relax`` keeps the additional PDB in ``af2_relaxed_location``.
Set ``batch=True`` only on newer ``cf-af2`` builds advertising ``--batch``.
