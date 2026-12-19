Protenix-v2 with ProtenixV2Cuda
===============================

Start with :doc:`colabfold_cuda`. For a simple prediction pass the FASTA
poses directly. To reuse an existing Protenix input, place its dictionary
or file path in a dataframe column. This example shows how the converter
assigns chain IDs for two copies of a sequence.

.. code-block:: python

    import json
    from pathlib import Path
    from protflow.jobstarters import LocalJobStarter
    from protflow.poses import Poses
    from protflow.tools import ProtenixV2Cuda

    poses = Poses(["ubiquitin.fa"], work_dir="cuda_examples")
    sequence = Path("ubiquitin.fa").read_text().splitlines()[1]
    poses.df["job"] = [{
        "name": "two_copies",
        "sequences": [{"proteinChain": {"sequence": sequence, "count": 2}}],
    }]
    runner = ProtenixV2Cuda(jobstarter=LocalJobStarter(max_cores=1))
    poses = runner.run(
        poses, prefix="ptx", json_column="job", seeds=[1, 2],
        options="--samples=2", return_top_n_models=1,
    )
    staged = json.loads(Path(poses.df.iloc[0].ptx_input_json).read_text())
    print(staged["sequences"][0]["protein"]["id"])
    print(poses.df[["ptx_seed", "ptx_sample", "ptx_ranking_score", "poses"]])

The staged job has chains A and B. Each seed contributes one row.
To keep both samples per seed omit ``return_top_n_models``.

Native Protenix inputs
----------------------

Supply one record per pose. A one-element JSON array is also accepted.
The converter handles protein, DNA and RNA sequences, counts, ions,
CCD or SMILES ligands, and local protein ``pairedMsaPath`` and
``unpairedMsaPath`` files. Relative paths resolve from the input JSON's
directory or the current working directory for dictionaries.
Use AF3 job JSON for more complex inputs such as templates or bonds.
Unsupported Protenix fields raise an error before job submission.
