"""
LocalFold Module
================

Runs the native CUDA structure predictors of `colabfold-cuda
<https://github.com/sokrypton/colabfold-cuda>`_ (the LocalFold backends) inside ProtFlow.

Detailed Description
--------------------
`colabfold-cuda` reimplements AlphaFold 3 and the models built on it, AlphaFold 2 and
ESMFold2 as standalone CUDA binaries. All of them read the **same AlphaFold 3 job file**
and write the **same output trio** next to ``--out``:

===========================================  ==========================================================
file                                          content
===========================================  ==========================================================
``<stem>.pdb`` / ``<stem>.cif``               the structure, B-factors are pLDDT
``<stem>_confidences.json``                   per-atom pLDDT, PAE matrix, contact probabilities, token ids
``<stem>_summary_confidences.json``           pTM, ipTM, chain-wise scores, mean pLDDT, ranking score
===========================================  ==========================================================

One runner therefore covers every model. :class:`LocalFold` maps the requested model onto
the binary that serves it:

* ``cf-af3`` - ``af3``, ``boltz2``, ``chai1``, ``protenix2``, ``intellifold2``,
  ``rosettafold3``, ``opendde``, ``opendde_v2``, ``openbind0``, ``mol1``, ``helico``
* ``cf-af2`` - ``model_{1..5}_ptm``, ``model_{1..5}_multimer_v3``
* ``cf-ef2`` - ``ef2-fast-600m``, ``ef2-fast-300m``, ``ef2-fast``, ``ef2``, ``ef2.1-fast``, ``ef2.1``

Inputs are AlphaFold 3 job JSONs. Poses in FASTA/PDB/CIF format are converted with
:func:`convert_poses_to_localfold_json`; entities, constraints, templates and bonds are
added with :class:`LocalFoldParams`, which follows the same pose-column convention as
``BoltzParams``: every field may be given literally or as the name of a column in
``poses.df`` (listed in ``poses_cols``) that is resolved per pose at write time.

Usage
-----
.. code-block:: python

    from protflow.poses import Poses
    from protflow.jobstarters import LocalJobStarter
    from protflow.tools.localfold import LocalFold, LocalFoldParams

    poses = Poses(poses="my_binders/*.fasta", work_dir="./out")
    params = LocalFoldParams()
    params.add_protein(sequence="MKV...", id="T")            # the target chain
    params.add_ligand(ligand="CC(=O)O", id="L", ligand_type="smiles")

    folder = LocalFold()
    poses = folder.run(
        poses=poses,
        prefix="boltz2_screen",
        model="boltz2",
        params=params,
        options="--samples=5 --recycles=3",
        jobstarter=LocalJobStarter(max_cores=1),
    )

Notes
-----
- Every ProtFlow pose becomes one fold. ``cf-af3`` and ``cf-ef2`` are driven through their
  ``--batch`` file (weights load once per job, every fold after the first is warm);
  ``cf-af2`` has no batch mode and gets one command per pose. Supplying ``pose_options``
  disables batching, as in the Boltz runner.
- Results always carry one index layer: the ranked output of a pose is
  ``<pose>_0001`` (best), ``<pose>_0002``, ... even when a single sample was requested,
  so ``index_layers=1`` holds for every backend and sample count.
- AlphaFold 3's weights are for academic non-commercial use and their first download asks
  you to accept DeepMind's terms. The runner never accepts them for you: pass
  ``accept_model_terms=True`` to :meth:`LocalFold.run` once you have read them.

Authors
-------
Adrian Tripp

Version
-------
0.1.0
"""
# general imports
import json
import logging
import os
import re
import shlex
from glob import glob
from pathlib import Path

# dependencies
import pandas as pd

# custom
from .. import load_config_path, require_config
from ..jobstarters import JobStarter, split_list
from ..poses import Poses
from ..runners import Runner, RunnerOutput, col_in_df, options_flags_to_string, parse_generic_options, prepend_cmd
from ..utils.biopython_tools import biopython_load_structure, get_sequence_from_pose, load_sequence_from_fasta

############################################ constants ############################################

AF3_DIALECT = "alphafold3"
AF3_VERSION = 4

#: models that run through ``cf-af3``
AF3_MODELS = (
    "af3", "boltz2", "chai1", "protenix2", "intellifold2", "rosettafold3",
    "opendde", "opendde_v2", "openbind0", "mol1", "helico",
)
#: models that run through ``cf-ef2``
EF2_MODELS = ("ef2-fast-600m", "ef2-fast-300m", "ef2-fast", "ef2", "ef2.1-fast", "ef2.1")
#: models that run through ``cf-af2``
AF2_MODELS = tuple(
    [f"model_{i}_ptm" for i in range(1, 6)] + [f"model_{i}_multimer_v3" for i in range(1, 6)]
)

#: model -> binary lookup used by :meth:`LocalFold.resolve_binary`
MODEL_BINARIES = {
    **{model: "cf-af3" for model in AF3_MODELS},
    **{model: "cf-ef2" for model in EF2_MODELS},
    **{model: "cf-af2" for model in AF2_MODELS},
}

#: binaries that fold many inputs in one process (``--batch=<file>``)
BATCH_CAPABLE_BINARIES = ("cf-af3", "cf-ef2")
#: only these two models were trained on pocket/contact constraints
CONSTRAINT_MODELS = ("boltz2", "chai1")
#: ESMFold2 checkpoints that read no alignment at all
EF2_SINGLE_SEQUENCE_MODELS = ("ef2-fast-600m", "ef2-fast-300m")
#: flags the runner owns - they are derived from poses and may not come through ``options``
RUNNER_OWNED_OPTIONS = ("job", "out", "batch", "serve", "server", "sequence", "model")

#: ``cf-af3``'s extra structures under ``--samples``/``--seeds``. Only ever matched against a
#: pose name that was really submitted - never used to guess what a pose is called.
_SAMPLE_SUFFIX = re.compile(r"^(?P<stem>.+?)(?:_seed(?P<seed>\d+))?_sample(?P<sample>\d+)$")
#: the shape of a published result, ``<pose>_0001``; two poses may not disagree about one
_POSE_INDEX_SUFFIX = re.compile(r"^(?P<stem>.+)_\d{4}$")

############################################ runner ############################################

class LocalFold(Runner):
    """
    Runner for the colabfold-cuda / LocalFold binaries (``cf-af3``, ``cf-af2``, ``cf-ef2``).

    Parameters
    ----------
    localfold_dir : str, optional
        Directory holding the built ``cf-*`` binaries (the colabfold-cuda checkout).
        Defaults to ``LOCALFOLD_DIR`` from the ProtFlow config.
    pre_cmd : str, optional
        Shell setup prepended to every command (module loads, container exec, exports).
        Defaults to ``LOCALFOLD_PRE_CMD``. Joined with ``;``, never with a bare space.
    weights_dir : str, optional
        Passed on as ``--weights-dir``. Defaults to ``LOCALFOLD_WEIGHTS_DIR`` if set in the
        config, otherwise the binaries' own default (``~/.cache/localfold``). On a cluster,
        point this at a shared path so array tasks do not each download the weights.
    jobstarter : JobStarter, optional
        Default jobstarter. One fold occupies one GPU process.

    Attributes
    ----------
    name : str
        ``"LocalFold"``; also the stem of the runner score file.
    index_layers : int
        Always 1 - outputs are ranked per pose as ``<pose>_0001``, ``<pose>_0002``, ...
    """
    def __init__(self, localfold_dir: str = None, pre_cmd: str = None, weights_dir: str = None, jobstarter: JobStarter = None):
        """Resolve the binary directory, the optional shell setup and the weights cache."""
        config = require_config()
        self.localfold_dir = str(localfold_dir or load_config_path(config, "LOCALFOLD_DIR"))
        self.pre_cmd = pre_cmd or load_config_path(config, "LOCALFOLD_PRE_CMD", is_pre_cmd=True)
        self.weights_dir = weights_dir or getattr(config, "LOCALFOLD_WEIGHTS_DIR", "") or None

        self.name = "LocalFold"
        self.index_layers = 1
        self.jobstarter = jobstarter

    def __str__(self):
        """Return the runner name."""
        return self.name

    ######################### command assembly #########################

    def resolve_binary(self, model: str) -> str:
        """
        Return the absolute path of the binary that serves ``model``.

        Parameters
        ----------
        model : str
            Model name, e.g. ``"af3"``, ``"boltz2"``, ``"model_1_multimer_v3"``, ``"ef2-fast"``.

        Returns
        -------
        str
            Path to ``cf-af3``, ``cf-af2`` or ``cf-ef2`` inside ``localfold_dir``.

        Raises
        ------
        KeyError
            If the model is not one of :data:`MODEL_BINARIES`.
        FileNotFoundError
            If the binary has not been built (run ``bash build.sh`` in the checkout).
        """
        if model not in MODEL_BINARIES:
            raise KeyError(
                f"Unknown LocalFold model '{model}'. Available models:\n"
                f"  cf-af3: {', '.join(AF3_MODELS)}\n  cf-af2: {', '.join(AF2_MODELS)}\n  cf-ef2: {', '.join(EF2_MODELS)}"
            )
        binary = os.path.join(self.localfold_dir, MODEL_BINARIES[model])
        if not os.path.isfile(binary):
            raise FileNotFoundError(
                f"{MODEL_BINARIES[model]} not found at {binary}. Build it with 'bash build.sh "
                f"{MODEL_BINARIES[model].removeprefix('cf-')}' in the colabfold-cuda checkout."
            )
        return binary

    def _parse_options(self, model: str, options: str, pose_option: str, accept_model_terms: bool, search_msa: bool) -> str:
        """
        Build the option string shared by a command, refusing runner-owned flags.

        Runner-owned flags (``--job``, ``--out``, ``--batch``, ``--serve``, ``--server``,
        ``--sequence``, ``--model``) are derived from the poses and the ``model`` argument;
        passing them through ``options`` is an error rather than a silent override.
        """
        opts, flags = parse_generic_options(options, pose_option)
        clashes = sorted({key for key in list(opts) + list(flags) if key in RUNNER_OWNED_OPTIONS})
        if clashes:
            raise KeyError(
                f"The LocalFold runner sets these options itself: {', '.join('--' + key for key in clashes)}. "
                "Use the runner's arguments (model=, output_format=, params=, poses) instead of :options:."
            )

        opts["model"] = model
        if self.weights_dir:
            opts["weights-dir"] = str(self.weights_dir)
        if search_msa and "search" not in flags:
            flags.append("search")
        if accept_model_terms and "accept-model-terms" not in opts:
            opts["accept-model-terms"] = "alphafold3"
        return options_flags_to_string(opts, flags, sep="--").strip()

    def _write_batch_files(self, jobs: list[tuple[str, str]], batch_dir: str, max_cores: int) -> list[str]:
        """
        Split ``(output_path, input_json)`` pairs into ``--batch`` files, one per job slot.

        Each line is ``<out> --job=<input.json>``, quoted as a shell would read it. The
        weights load once per file and every fold after the first is warm.
        """
        os.makedirs(batch_dir, exist_ok=True)
        batch_files = []
        for i, sublist in enumerate(split_list(jobs, n_sublists=max_cores), start=1):
            if not sublist:
                continue
            batch_file = os.path.join(batch_dir, f"batch_{str(i).zfill(4)}.txt")
            with open(batch_file, "w", encoding="UTF-8") as handle:
                handle.writelines(f"{shlex.quote(out)} --job={shlex.quote(job)}\n" for out, job in sublist)
            batch_files.append(batch_file)
        return batch_files

    def _write_cmds(self, binary: str, jobs: list[tuple[str, str]], parsed_options: list[str], batch_files: list[str] = None) -> list[str]:
        """
        Compose the shell commands, one per batch file or one per pose.

        Returns
        -------
        list of str
            ``{binary} --batch=<file> {options}`` when batching, otherwise
            ``{binary} --job=<input.json> --out=<output> {options}``; ``pre_cmd`` is
            prepended with :func:`protflow.runners.prepend_cmd`.
        """
        if batch_files:
            cmds = [f"{binary} --batch={shlex.quote(batch_file)} {opts}".strip() for batch_file, opts in zip(batch_files, parsed_options)]
        else:
            cmds = [
                f"{binary} --job={shlex.quote(job)} --out={shlex.quote(out)} {opts}".strip()
                for (out, job), opts in zip(jobs, parsed_options)
            ]
        if self.pre_cmd:
            cmds = prepend_cmd(cmds=cmds, pre_cmd=self.pre_cmd)
        return cmds

    ######################### input checks #########################

    @staticmethod
    def check_jobs_for_model(job_files: list[str], model: str) -> None:
        """
        Refuse job files the chosen model cannot fold, before any job is submitted.

        The binaries refuse such inputs themselves (by name, with a nonzero exit), but a
        whole array job would have to run first. Checked here:

        - ``cf-af2`` folds protein chains only: ligands, DNA, RNA and declared bonds are refused.
        - pocket/contact ``constraints`` are read by Boltz-2 and Chai-1 only.
        - the fast ESMFold2 checkpoints and Helico read no alignment and no template.

        Raises
        ------
        ValueError
            Naming the offending job file and what it carries.
        """
        binary = MODEL_BINARIES[model]
        for job_file in job_files:
            with open(job_file, "r", encoding="UTF-8") as handle:
                job = json.load(handle)
            entities = {key for entry in job.get("sequences", []) for key in entry}
            if binary == "cf-af2":
                forbidden = entities - {"protein"}
                if forbidden:
                    raise ValueError(f"AlphaFold 2 ({model}) folds protein chains only, but {job_file} carries: {', '.join(sorted(forbidden))}.")
                if job.get("bondedAtomPairs"):
                    raise ValueError(f"AlphaFold 2 ({model}) has no declared bonds, but {job_file} carries bondedAtomPairs.")
            if job.get("constraints") and model not in CONSTRAINT_MODELS:
                raise ValueError(f"{job_file} carries constraints, which only {' and '.join(CONSTRAINT_MODELS)} read. Current model: {model}.")
            if model in EF2_SINGLE_SEQUENCE_MODELS or model == "helico":
                for entry in job.get("sequences", []):
                    protein = entry.get("protein", {})
                    if protein.get("unpairedMsa") or protein.get("pairedMsa") or protein.get("templates"):
                        raise ValueError(f"Model {model} reads no alignment and no template, but {job_file} carries one.")

    ######################### run #########################

    def run(self, poses: Poses, prefix: str, jobstarter: JobStarter = None, model: str = "af3", options: str = None,
            pose_options: str | list[str] = None, params: "LocalFoldParams" = None, msa_setting: str = "empty",
            output_format: str = "pdb", accept_model_terms: bool = False, batch: bool = True,
            collect_confidences: bool = False, overwrite: bool = False) -> Poses:
        """
        Fold every pose with one colabfold-cuda model and merge the results into ``poses``.

        Parameters
        ----------
        poses : Poses
            Input poses. FASTA, PDB/CIF poses are converted to AlphaFold 3 job JSONs with
            :func:`convert_poses_to_localfold_json` (sequences only - no coordinates, no ligands);
            poses that are already ``.json`` are used as they are.
        prefix : str
            Run name below ``poses.work_dir`` and prefix of the result columns.
        jobstarter : JobStarter, optional
            Overrides the runner's and the poses' default jobstarter.
        model : str, optional
            Which checkpoint to fold with; selects the binary. Default ``"af3"``.
        options : str, optional
            Flags passed to the binary, e.g. ``"--samples=5 --recycles=10 --steps=200"``.
            ``--model``, ``--job``, ``--out`` and the batch/serve flags are the runner's.
        pose_options : str or list[str], optional
            Column of ``poses.df`` with per-pose flags. Supplying them disables batching
            (one command per pose), since a ``--batch`` line only takes input and sampler flags.
        params : LocalFoldParams, optional
            Entities, constraints, templates and bonds to add to every pose's job file.
        msa_setting : str, optional
            ``"empty"`` (default) folds from the single sequence. ``"server"`` adds ``--search``,
            which sends the sequences to the ColabFold MMseqs2 server (``--msa-server=`` in
            ``options`` names your own). Per-chain alignments are given inline instead through
            :meth:`LocalFoldParams.add_protein` or ``add_poses_MSA``.
        output_format : str, optional
            ``"pdb"`` (default) or ``"cif"``.
        accept_model_terms : bool, optional
            Accept DeepMind's AlphaFold 3 weight terms (``--accept-model-terms=alphafold3``).
            Required for ``model="af3"``: without a terminal the first weight download stops.
        batch : bool, optional
            Use ``--batch`` for ``cf-af3``/``cf-ef2``. ``cf-af2`` has no batch mode.
        collect_confidences : bool, optional
            Also read ``*_confidences.json`` into the score table (PAE matrix, per-atom pLDDT,
            contact probabilities). Off by default - the paths are always kept.
        overwrite : bool, optional
            Recompute instead of reusing the cached score file.

        Returns
        -------
        Poses
            Poses pointing at the ranked structures, with the summary confidences
            (``ptm``, ``iptm``, ``plddt``, ``ranking_score``, chain-wise scores, ...) and the
            ``confidences_location`` / ``summary_confidences_location`` paths as columns.

        Raises
        ------
        KeyError
            Unknown model, or a runner-owned flag in ``options``.
        ValueError
            A job file the model cannot fold, an unusable ``msa_setting``, or no output at all.
        """
        # setup runner
        work_dir, jobstarter = self.generic_run_setup(
            poses=poses,
            prefix=prefix,
            jobstarters=[jobstarter, self.jobstarter, poses.default_jobstarter]
        )

        # sanitize
        options = options or ""
        output_format = output_format.lstrip(".")
        if output_format not in ("pdb", "cif"):
            raise ValueError(f":output_format: must be 'pdb' or 'cif', not {output_format}.")

        # check for output
        scorefile = os.path.join(work_dir, f"{self.name}_scores.{poses.storage_format}")
        if (cached := self.check_for_existing_scorefile(scorefile=scorefile, overwrite=overwrite)) is not None:
            logging.info(f"Found existing scorefile at {scorefile}. Returning {len(cached.index)} poses from previous run without running calculations.")
            return RunnerOutput(poses=poses, results=cached, prefix=prefix, index_layers=self.index_layers).return_poses()

        # resolve binary and MSA strategy before anything is written
        binary = self.resolve_binary(model)
        search_msa = _parse_msa_setting(msa_setting, model)
        if model == "af3" and not accept_model_terms:
            raise ValueError(
                "AlphaFold 3's weights are Google DeepMind's, for academic non-commercial use, and their first "
                "download asks you to accept the terms "
                "(https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md). "
                "Pass accept_model_terms=True once you have read them, or fold with another model."
            )

        #### write localfold inputs
        if not all(fp.endswith(".json") for fp in poses.poses_list()):
            convert_poses_to_localfold_json(poses, prefix=f"{prefix}/poses_json", msa=msa_setting)

        if params:
            params.generate_json_files(poses, os.path.join(work_dir, "localfold_inputs"))

        self.check_jobs_for_model(poses.poses_list(), model)

        # one fold per pose: (output path, input json)
        check_pose_name_collisions(poses.df["poses_description"])
        os.makedirs(out_dir := os.path.join(work_dir, "output"), exist_ok=True)
        jobs = [
            (os.path.join(out_dir, f"{pose['poses_description']}.{output_format}"), os.path.abspath(pose["poses"]))
            for pose in poses
        ]

        # batch where the binary supports it and no per-pose flags are needed
        use_batch = batch and MODEL_BINARIES[model] in BATCH_CAPABLE_BINARIES and not pose_options
        if use_batch:
            batch_files = self._write_batch_files(jobs, os.path.join(work_dir, "batch_files"), jobstarter.max_cores)
            per_job_options = [None] * len(batch_files)
        else:
            if pose_options:
                logging.info("Pose options specified. Running one command per pose.")
            elif MODEL_BINARIES[model] == "cf-af2":
                logging.info("cf-af2 has no batch mode. Running one command per pose.")
            batch_files = None
            per_job_options = self.prep_pose_options(poses, pose_options) if pose_options else [None] * len(jobs)

        parsed_options = [
            self._parse_options(model, options, pose_option, accept_model_terms, search_msa)
            for pose_option in per_job_options
        ]

        # run
        jobstarter.start(
            cmds=self._write_cmds(binary, jobs, parsed_options, batch_files),
            jobname=self.name,
            output_path=work_dir,
        )

        # collect scores
        scores = collect_localfold_scores(out_dir, output_format=output_format, collect_confidences=collect_confidences)

        # output safety
        if len(scores) == 0:
            structures = [path for path in glob(os.path.join(out_dir, f"*.{output_format}")) if not os.path.islink(path)]
            summaries = glob(os.path.join(out_dir, "*_summary_confidences.json"))
            raise RuntimeError(
                f"{self} produced no predictions: {out_dir} holds {len(structures)} .{output_format} file(s) "
                f"and {len(summaries)} *_summary_confidences.json file(s). A fold counts only with both. "
                f"Check the logs in {work_dir}."
            )
        if (missing := {Path(out).stem for out, _ in jobs} - set(scores["input_description"])):
            raise RuntimeError(f"{self} did not fold {len(missing)} of {len(jobs)} poses, e.g. {sorted(missing)[:3]}. Check the logs in {work_dir}.")

        logging.info(f"Saving scores of {self} at {scorefile}")
        self.save_runner_scorefile(scores=scores, scorefile=scorefile)

        logging.info(f"{self} finished. Returning {len(scores.index)} poses.")
        return RunnerOutput(poses=poses, results=scores, prefix=prefix, index_layers=self.index_layers).return_poses()


############################################ score collection ############################################

def _read_json(path: str) -> dict:
    """Read a JSON file into a dict."""
    with open(path, "r", encoding="UTF-8") as handle:
        return json.load(handle)


def _flatten_summary(summary: dict) -> dict:
    """Keep the summary confidences as they are and add the ProtFlow-wide ``plddt`` alias."""
    scores = dict(summary)
    if "mean_plddt" in summary:
        scores["plddt"] = summary["mean_plddt"]
    return scores


def _rank_structures(rows: list[dict]) -> list[dict]:
    """Sort one pose's outputs best first, by ranking score where the model writes one."""
    def _key(row: dict) -> tuple:
        for column in ("ranking_score", "iptm", "ptm", "plddt"):
            if (value := row.get(column)) is not None and isinstance(value, (int, float)):
                return (0, -float(value))
        return (1, 0.0)
    return sorted(rows, key=_key)


def _parents_on_disk(folds: dict) -> set:
    """
    Name the poses of a bare output directory, where the submitted names cannot be read.

    Falls back on the one naming property the binaries guarantee: ``cf-af3`` writes the
    best sample a second time under the plain pose name, so a ``<stem>_sample<k>`` file
    belongs to ``<stem>`` only when ``<stem>``'s own structure is there as well. Everything
    else is a pose in its own right, whatever it is called.
    """
    samples = {
        base for base in folds
        if (match := _SAMPLE_SUFFIX.match(base)) and match.group("stem") in folds
    }
    return set(folds) - samples


def check_pose_name_collisions(pose_names) -> None:
    """
    Refuse a set of pose names in which one pose is named like another pose's ranked output.

    Results are published as ``<pose>_0001.<fmt>``, ``<pose>_0002.<fmt>``, ..., so a run
    carrying both ``design`` and ``design_0001`` has two poses competing for the file name
    ``design_0001.<fmt>``: the fold of ``design_0001`` itself, and the best model of
    ``design``. Nothing downstream could tell them apart, so this is refused up front
    rather than resolved by a guess.

    Parameters
    ----------
    pose_names : iterable of str
        The pose descriptions of one run.

    Raises
    ------
    ValueError
        Naming each colliding pair.
    """
    names = set(pose_names)
    collisions = sorted(
        (match.group("stem"), name)
        for name in names
        if (match := _POSE_INDEX_SUFFIX.match(name)) and match.group("stem") in names
    )
    if collisions:
        pairs = "; ".join(f"'{stem}' and '{name}'" for stem, name in collisions)
        raise ValueError(
            f"These poses cannot be folded in one run, because the second is named like the ranked "
            f"output of the first: {pairs}. LocalFold publishes every pose's models as "
            f"'<pose>_0001', '<pose>_0002', ..., so the two would collide. Rename one of each pair, "
            f"or fold them in separate runs."
        )


def _submitted_inputs(out_dir: str) -> set | None:
    """
    Read the names of the submitted poses out of the run directory holding ``out_dir``.

    One fold writes ``<pose>.<fmt>`` plus its two confidence files, all flat in ``output/``,
    so a name alone cannot say whether ``design_0001`` is a pose of its own or something the
    collector derived. The run directory answers that: the runner writes the inputs beside
    ``output/`` and the jobstarter writes the commands next to them. Checked in turn:

    - ``batch_files/*.txt``  - ``<out.<fmt>> --job=<in.json>`` per fold
    - ``localfold_inputs/*.json``, ``poses_json/*.json`` - the job files written per pose
    - ``*_cmds*`` - the jobstarter's command file, for a run of one command per pose

    Returns
    -------
    set or None
        The pose names, or ``None`` when the directory holds none of the above (a bare
        directory of outputs); the caller then falls back to reading every ``_sample<N>``
        as a diffusion sample.
    """
    run_dir = os.path.dirname(os.path.abspath(out_dir))
    names = set()

    for batch_file in sorted(glob(os.path.join(run_dir, "batch_files", "*.txt"))):
        with open(batch_file, "r", encoding="UTF-8") as handle:
            names.update(Path(shlex.split(line)[0]).stem for line in handle if line.strip())

    for sub_dir in ("localfold_inputs", "poses_json"):
        names.update(Path(job).stem for job in glob(os.path.join(run_dir, sub_dir, "*.json")))

    for cmd_file in sorted(glob(os.path.join(run_dir, "*_cmds*"))):
        with open(cmd_file, "r", encoding="UTF-8") as handle:
            for line in handle:
                names.update(
                    Path(token.removeprefix("--out=")).stem
                    for token in shlex.split(line) if token.startswith("--out=")
                )

    return names or None


def collect_localfold_scores(out_dir: str, output_format: str = "pdb", collect_confidences: bool = False) -> pd.DataFrame:
    """
    Collect the outputs of a LocalFold run into one DataFrame.

    Every structure that carries a ``*_summary_confidences.json`` becomes one row. Each pose's
    rows are ranked best first and published under a symlink ``<pose>_0001.<fmt>``,
    ``<pose>_0002.<fmt>``, ... so that results carry exactly one index layer whatever the
    backend and sample count.

    No suffix of a pose's own name is interpreted. The names that were submitted are read off
    the run directory by :func:`_submitted_inputs`, and each output is matched against them:
    a file named exactly like a submitted pose is that pose's fold, and only the remaining
    files are matched against ``<submitted pose>_sample<k>`` / ``<submitted pose>_seed<s>_sample<k>``,
    the extra structures ``cf-af3`` writes under ``--samples``/``--seeds``. An exact name always
    wins over a sample reading, so ``design`` and ``design_sample0`` can both be poses of the
    same run. Where a pose has samples, they are the rows and the duplicated best-sample file
    at the plain name is dropped.

    Called on a bare directory with no run directory around it, the submitted names cannot be
    read and one documented property of the binaries stands in for them: a ``_sample<k>`` file
    belongs to a parent only when that parent's own structure is on disk, which ``cf-af3``
    always writes alongside the samples.

    Parameters
    ----------
    out_dir : str
        Directory the runner pointed ``--out`` into.
    output_format : str, optional
        ``"pdb"`` or ``"cif"``.
    collect_confidences : bool, optional
        Merge ``*_confidences.json`` (PAE matrix, per-atom pLDDT, contact probabilities,
        token ids) into the table as well. Off by default: those arrays are large.

    Returns
    -------
    pandas.DataFrame
        One row per ranked model with ``description``, ``location``, ``input_description``,
        ``model_rank``, ``seed``, ``sample``, every summary confidence (``ptm``, ``iptm``,
        ``plddt``, ``mean_plddt``, ``ranking_score``, ``chain_*``, ``has_clash``,
        ``fraction_disordered``) and the artifact paths ``confidences_location``,
        ``summary_confidences_location``, ``ranking_scores_location``, ``msa_location``,
        ``relaxed_location``.
    """
    out_dir = os.path.abspath(out_dir)          # location columns are always absolute, even on a direct call

    # every finished fold: a structure with its summary confidences beside it. The ranked
    # symlinks of an earlier collection carry no summary file and so never turn up here.
    folds = {}
    for summary_file in sorted(glob(os.path.join(out_dir, "*_summary_confidences.json"))):
        base = os.path.basename(summary_file).removesuffix("_summary_confidences.json")
        structure = os.path.join(out_dir, f"{base}.{output_format}")
        if os.path.isfile(structure) and not os.path.islink(structure):
            folds[base] = (structure, summary_file)

    inputs = _submitted_inputs(out_dir) or _parents_on_disk(folds)
    check_pose_name_collisions(inputs)

    # attribute every fold to the pose it came from: the exact name first, then that pose's
    # samples. Longest name first, so <x>_seed1 claims its own samples before <x> can.
    origin = {base: (base, None, None) for base in folds if base in inputs}
    for pose in sorted(inputs, key=len, reverse=True):
        sample_of_pose = re.compile(rf"^{re.escape(pose)}(?:_seed(?P<seed>\d+))?_sample(?P<sample>\d+)$")
        for base in folds:
            if base not in origin and (match := sample_of_pose.match(base)):
                origin[base] = (pose, match.group("seed"), match.group("sample"))

    poses = {}
    for base, (pose, seed, sample) in origin.items():
        structure, summary_file = folds[base]
        row = {
            "input_description": pose,
            "seed": int(seed) if seed is not None else None,
            "sample": int(sample) if sample is not None else None,
            "raw_location": structure,
            "summary_confidences_location": summary_file,
            "confidences_location": os.path.join(out_dir, f"{base}_confidences.json"),
        }
        row.update(_flatten_summary(_read_json(summary_file)))
        if collect_confidences and os.path.isfile(row["confidences_location"]):
            row.update(_read_json(row["confidences_location"]))
        poses.setdefault(pose, []).append(row)

    ranked = {}
    for pose, rows in poses.items():
        if len(rows) > 1:
            rows = [row for row in rows if row["sample"] is not None]  # drop the duplicated best-sample file
        ranked[pose] = _rank_structures(rows)

    # nothing is published before every name is known to be free: a half-written output
    # directory is worse than a refusal, and the error names what would have been lost.
    clashes = sorted(
        f"{pose}_{str(rank).zfill(4)}.{output_format}"
        for pose, rows in ranked.items()
        for rank, _ in enumerate(rows, start=1)
        if f"{pose}_{str(rank).zfill(4)}" in folds
    )
    if clashes:
        raise ValueError(
            f"Ranking the poses of {out_dir} would overwrite finished folds of other poses: "
            f"{', '.join(clashes)}. Rename the poses so that none is called '<other pose>_<four digits>'."
        )

    scores = []
    for pose, rows in ranked.items():
        for rank, row in enumerate(rows, start=1):
            location = os.path.join(out_dir, f"{pose}_{str(rank).zfill(4)}.{output_format}")
            target = os.path.basename(row["raw_location"])
            if os.path.islink(location) or os.path.isfile(location):
                os.remove(location)
            os.symlink(target, location)

            row["model_rank"] = rank
            row["location"] = location
            row["description"] = Path(location).stem
            for column, path in (
                ("ranking_scores_location", os.path.join(out_dir, f"{pose}_ranking_scores.csv")),
                ("msa_location", os.path.join(out_dir, f"{pose}.a3m")),
                ("relaxed_location", os.path.join(out_dir, f"{pose}_relaxed.{output_format}")),
            ):
                row[column] = path if os.path.isfile(path) else None
            scores.append(row)

    frame = pd.DataFrame(scores)
    return frame.drop(columns="raw_location") if len(frame) else frame


############################################ input preparation ############################################

def _parse_msa_setting(msa_setting: str, model: str) -> bool:
    """
    Resolve ``msa_setting`` into "does the command need ``--search``".

    ``"empty"`` (or ``None``) folds from the single sequence, ``"server"`` searches the
    ColabFold MMseqs2 server. A per-chain alignment is given inline in the job file instead.
    """
    allowed = {"empty", "server", None, ""}
    if msa_setting not in allowed:
        raise ValueError(
            f":msa_setting: must be one of {sorted(str(setting) for setting in allowed)}, not '{msa_setting}'. "
            "Give a per-chain alignment inline with LocalFoldParams.add_protein(msa=<a3m file>) instead."
        )
    if msa_setting != "server":
        return False
    if MODEL_BINARIES[model] == "cf-ef2":
        raise ValueError(
            f"ESMFold2 ({model}) has no alignment search: its language model stands in for the MSA. "
            "Use msa_setting='empty', or pass an alignment inline to one of the released ef2 checkpoints."
        )
    return True


def _read_msa(msa: str) -> str:
    """Return an alignment as A3M text, reading it from disk if ``msa`` is a path."""
    if msa is None or msa is False or msa in ("empty", "server", ""):
        return ""
    if os.path.isfile(msa):
        with open(msa, "r", encoding="UTF-8") as handle:
            return handle.read()
    if msa.lstrip().startswith(">"):
        return msa
    raise FileNotFoundError(f"MSA file not found: {msa}. Give a path to an .a3m file, its contents, 'empty' or 'server'.")


def _normalize_modifications(modifications: list[dict] | None, kind: str = "protein") -> list[dict] | None:
    """
    Validate residue modifications and write them in AlphaFold 3's spelling.

    Accepts AlphaFold 3's own keys (``ptmType``/``ptmPosition``, ``modificationType``/
    ``basePosition``) and the Boltz spelling (``ccd``/``position``), and returns the AlphaFold 3
    form for the entity kind: ``ptmType``/``ptmPosition`` for proteins, ``modificationType``/
    ``basePosition`` for DNA and RNA.
    """
    if modifications is None:
        return None
    if not (isinstance(modifications, list) and all(isinstance(elem, dict) for elem in modifications)):
        raise ValueError(f':modifications: must be a list of dicts, e.g. [{{"ccd": "SEP", "position": 3}}]. Got: {modifications}')

    type_key, position_key = ("ptmType", "ptmPosition") if kind == "protein" else ("modificationType", "basePosition")
    normalized = []
    for modification in modifications:
        ccd = modification.get("ccd", modification.get("ptmType", modification.get("modificationType")))
        position = modification.get("position", modification.get("ptmPosition", modification.get("basePosition")))
        if ccd is None or position is None:
            raise KeyError(
                f'A modification needs a CCD code and a 1-based position: [{{"ccd": "SEP", "position": 3}}] '
                f'or AlphaFold 3\'s {{"{type_key}": "SEP", "{position_key}": 3}}. Culprit: {modification}'
            )
        normalized.append({type_key: ccd, position_key: int(position)})
    return normalized


def convert_poses_to_localfold_json(poses: Poses, prefix: str, msa: str = "empty", seeds: list[int] = None,
                                    overwrite: bool = True, reset_poses: bool = True) -> None:
    """
    Write one AlphaFold 3 job file per pose, from the pose's sequences.

    Reads the protein sequence(s) of each pose - a FASTA (chains split on ``:`` or ``/``) or
    the sequences of a PDB/CIF - and writes ``{poses.work_dir}/{prefix}/<pose>.json`` in the
    open AlphaFold 3 dialect, which every colabfold-cuda binary reads. Ligands, nucleic acids,
    constraints and templates are added afterwards with :class:`LocalFoldParams`.

    Parameters
    ----------
    poses : Poses
        Poses in ``.fa``/``.fasta``/``.pdb``/``.cif`` format.
    prefix : str
        Subdirectory below ``poses.work_dir`` for the job files.
    msa : str, optional
        ``"empty"`` or ``"server"`` leave the alignment to the command line; a path to an
        ``.a3m`` file is inlined as ``unpairedMsa`` on every protein chain (the binaries
        refuse ``unpairedMsaPath``, so an alignment has to travel inside the job file).
    seeds : list[int], optional
        ``modelSeeds`` of the job. ``cf-af3`` folds every seed; ``cf-af2`` uses the first to
        sample the alignment; ``cf-ef2`` ignores them (it takes ``--seed``).
    overwrite : bool, optional
        Rewrite job files that already exist.
    reset_poses : bool, optional
        Point ``poses.df["poses"]`` at the new job files.

    Returns
    -------
    None
    """
    def _check_prefix(poses, prefix):
        if f"{prefix}_location" in poses.df.columns or f"{prefix}_description" in poses.df.columns:
            raise KeyError(f"Column {prefix} found in Poses DataFrame! Pick different Prefix!")

    def _determine_split_char(seq: str) -> str:
        return ":" if ":" in seq else "/"

    # create output folder
    out_dir = os.path.join(os.path.abspath(poses.work_dir), prefix)
    os.makedirs(out_dir, exist_ok=True)

    # check if outputs already exist
    out_fn_list = [
        os.path.join(out_dir, os.path.splitext(os.path.basename(pose))[0] + ".json")
        for pose in poses.poses_list()
    ]
    if all(os.path.isfile(out_fn) for out_fn in out_fn_list) and not overwrite:
        logging.info(f"LocalFold json files exist at {out_dir}. Skipping creation to save time.")
        if reset_poses:
            poses.df["poses"] = out_fn_list
        return None

    # sanity
    _check_prefix(poses, prefix)

    # read sequences, which differs between fasta and structure poses
    pose_list = poses.poses_list()
    if all(pose.endswith((".fa", ".fas", ".fasta")) for pose in pose_list):
        sequences = [str(load_sequence_from_fasta(pose, return_multiple_entries=False).seq) for pose in pose_list]
        sequence_dict_list = [
            {idx_to_char(i): chain_seq for i, chain_seq in enumerate(seq.split(_determine_split_char(seq)))}
            for seq in sequences
        ]
    elif all(pose.endswith((".pdb", ".cif")) for pose in pose_list):
        sequence_dict_list = [get_sequence_from_pose(biopython_load_structure(pose), with_chains=True) for pose in pose_list]
    else:
        raise TypeError("LocalFold only supports poses in .pdb, .cif, .fa or .json format!")

    unpaired_msa = _read_msa(msa)
    for sequence_dict, out_fn in zip(sequence_dict_list, out_fn_list):
        job = {
            "name": Path(out_fn).stem,
            "sequences": [
                {"protein": {"id": chain, "sequence": sequence, **({"unpairedMsa": unpaired_msa, "pairedMsa": ""} if unpaired_msa else {})}}
                for chain, sequence in sequence_dict.items()
            ],
            "dialect": AF3_DIALECT,
            "version": AF3_VERSION,
        }
        if seeds:
            job["modelSeeds"] = [int(seed) for seed in seeds]
        localfold_json_writer(out_fn, job)

    if reset_poses:
        poses.df["poses"] = out_fn_list
    return None


class LocalFoldParams:
    """
    Builder for the AlphaFold 3 job files a LocalFold run reads.

    Collects proteins, DNA, RNA, ligands, constraints, templates, bonds and a user CCD, and
    renders them into every pose's job file with :meth:`generate_json_files`. As in
    ``BoltzParams``, each field is either a literal or the name of a column in ``poses.df``:
    list the keys that are column names in ``poses_cols`` and they are resolved per pose.

    Notes
    -----
    - Chain ids follow the AlphaFold 3 convention (``id="A"``, or ``id=["A", "B"]`` for copies).
    - Modifications may be written as ``{"ccd": "SEP", "position": 3}`` or in AlphaFold 3's own
      spelling; both are normalised on the way out.
    - Alignments and templates are inlined into the job file: the binaries refuse the
      ``*Path`` fields that point at a file beside the JSON.
    - Pocket and contact constraints are read by Boltz-2 and Chai-1 only; the runner refuses
      them for any other model before submitting.
    """
    def __init__(self):
        """Start an empty parameter collection."""
        self.proteins = []
        self.dna = []
        self.rna = []
        self.ligands = []
        self.constraints = []
        self.templates = []
        self.bonded_atom_pairs = []
        self.user_ccd = None
        self.poses_msa = None
        self.poses_modifications = []

    ######################### entities #########################

    def add_protein(self, sequence: str, id: str, msa: str = None, modifications: list[dict] = None,  # pylint: disable=W0622
                    templates: list[dict] = None, poses_cols: list[str] = None) -> None:
        """
        Add a protein chain.

        Parameters
        ----------
        sequence : str
            One-letter sequence, or the name of a column holding it.
        id : str or list[str]
            Chain id, or a list of ids to place several copies of the chain.
        msa : str, optional
            Path to an ``.a3m`` file (or its text) inlined as ``unpairedMsa`` for this chain.
            Left out, the chain follows the run's ``msa_setting``.
        modifications : list[dict], optional
            e.g. ``[{"ccd": "SEP", "position": 3}]`` (1-based).
        templates : list[dict], optional
            AlphaFold 3 template entries (``mmcif`` text, ``queryIndices``, ``templateIndices``).
            Prefer :meth:`add_template`, which reads an mmCIF file for you.
        poses_cols : list[str], optional
            Keys whose values name a column of ``poses.df``.
        """
        poses_cols = poses_cols or []
        protein = {
            "id": id,
            "sequence": sequence,
            "unpairedMsa": msa,
            "modifications": modifications if "modifications" in poses_cols else _normalize_modifications(modifications),
            "templates": templates,
        }
        self.proteins.append({key: (val, key in poses_cols) for key, val in protein.items()})

    def add_dna(self, sequence: str, id: str, modifications: list[dict] = None, poses_cols: list[str] = None) -> None:  # pylint: disable=W0622
        """Add a DNA chain (``sequence``, ``id``, optional ``modifications``)."""
        poses_cols = poses_cols or []
        dna = {
            "id": id,
            "sequence": sequence,
            "modifications": modifications if "modifications" in poses_cols else _normalize_modifications(modifications, kind="dna"),
        }
        self.dna.append({key: (val, key in poses_cols) for key, val in dna.items()})

    def add_rna(self, sequence: str, id: str, modifications: list[dict] = None, msa: str = None, poses_cols: list[str] = None) -> None:  # pylint: disable=W0622
        """Add an RNA chain. RNA may carry an ``unpairedMsa`` as well."""
        poses_cols = poses_cols or []
        rna = {
            "id": id,
            "sequence": sequence,
            "unpairedMsa": msa,
            "modifications": modifications if "modifications" in poses_cols else _normalize_modifications(modifications, kind="rna"),
        }
        self.rna.append({key: (val, key in poses_cols) for key, val in rna.items()})

    def add_ligand(self, ligand: str, id: str, ligand_type: str = "smiles", poses_cols: list[str] = None) -> None:  # pylint: disable=W0622
        """
        Add a ligand, an ion or a glycan component.

        Parameters
        ----------
        ligand : str
            A SMILES string, or a CCD code (``"ATP"``), or several codes for a glycan
            (``"NAG,NAG,BMA"`` or a list) when ``ligand_type="ccd"``.
        id : str or list[str]
            Chain id(s) of the ligand.
        ligand_type : str, optional
            ``"smiles"`` (default) or ``"ccd"``.
        poses_cols : list[str], optional
            Keys whose values name a column of ``poses.df``. Use the key ``"ligand"`` for the
            molecule itself.
        """
        poses_cols = poses_cols or []
        if ligand_type not in ("smiles", "ccd"):
            raise ValueError(f":ligand_type: must be 'smiles' or 'ccd', not {ligand_type}.")
        key = "smiles" if ligand_type == "smiles" else "ccdCodes"
        value = ligand
        if ligand_type == "ccd" and not ("ligand" in poses_cols):
            value = [code.strip() for code in ligand.split(",")] if isinstance(ligand, str) else list(ligand)
        self.ligands.append({
            "id": (id, "id" in poses_cols),
            key: (value, "ligand" in poses_cols),
        })

    ######################### job-level entries #########################

    def add_constraint(self, constraint_type: str, poses_cols: list[str] = None, **kwargs) -> None:
        """
        Add a pocket or contact constraint (Boltz-2 and Chai-1 only).

        Examples
        --------
        >>> params.add_constraint("contact", token1=["A", 10], token2=["B", 44], max_distance=8.0)
        >>> params.add_constraint("pocket", binder="B", contacts=[["A", 9], ["A", 12]], max_distance=6.0)
        """
        poses_cols = poses_cols or []
        self.constraints.append({constraint_type: {key: (val, key in poses_cols) for key, val in kwargs.items()}})

    def add_template(self, template: str, chain_id: str = None, query_indices: list[int] = None,
                     template_indices: list[int] = None, poses_cols: list[str] = None) -> None:
        """
        Attach a structural template to a protein chain of the job.

        Parameters
        ----------
        template : str
            Path to an mmCIF file (its text is inlined - the binaries refuse ``mmcifPath``),
            or the mmCIF text itself, or the name of a column holding either.
        chain_id : str, optional
            Which protein chain of the job the template belongs to. ``None`` attaches it to
            every protein chain.
        query_indices, template_indices : list[int], optional
            0-based residue correspondence between query and template; both or neither.
        poses_cols : list[str], optional
            Keys whose values name a column of ``poses.df`` (``"template"``, ``"chain_id"``, ...).
        """
        poses_cols = poses_cols or []
        if (query_indices is None) != (template_indices is None):
            raise ValueError("queryIndices and templateIndices are two lists of one length - give both or neither.")
        self.templates.append({
            "template": (template, "template" in poses_cols),
            "chain_id": (chain_id, "chain_id" in poses_cols),
            "queryIndices": (query_indices, "query_indices" in poses_cols),
            "templateIndices": (template_indices, "template_indices" in poses_cols),
        })

    def add_bonded_atom_pair(self, atom_1: list, atom_2: list, poses_cols: list[str] = None) -> None:
        """
        Declare a covalent bond between two atoms, each named ``[chain_id, res_id, atom_name]``.

        Examples
        --------
        >>> params.add_bonded_atom_pair(["A", 12, "SG"], ["B", 1, "C25"])   # a covalent inhibitor
        """
        poses_cols = poses_cols or []
        self.bonded_atom_pairs.append({
            "atom_1": (atom_1, "atom_1" in poses_cols),
            "atom_2": (atom_2, "atom_2" in poses_cols),
        })

    def add_user_ccd(self, user_ccd: str) -> None:
        """Define components of your own: an mmCIF chemical-component file (path or text)."""
        if os.path.isfile(user_ccd):
            with open(user_ccd, "r", encoding="UTF-8") as handle:
                user_ccd = handle.read()
        self.user_ccd = user_ccd

    ######################### entries bound to the pose's own chains #########################

    def add_poses_MSA(self, msa: str, poses_cols: list[str] = None) -> None:  # pylint: disable=C0103
        """
        Give the pose's own protein chains an alignment, usually from a column of a3m paths.

        Examples
        --------
        >>> params.add_poses_MSA(msa="msa_path", poses_cols=["msa"])
        """
        poses_cols = poses_cols or []
        self.poses_msa = (msa, "msa" in poses_cols)

    def add_poses_modification(self, position: int, ccd: str, poses_cols: list[str] = None) -> None:
        """Add a modified residue to the pose's own protein chains (1-based position)."""
        poses_cols = poses_cols or []
        self.poses_modifications.append({
            "position": (position, "position" in poses_cols),
            "ccd": (ccd, "ccd" in poses_cols),
        })

    ######################### rendering #########################

    def generate_json_files(self, poses: Poses, out_dir: str, reset_poses: bool = True) -> None:
        """
        Render the collected parameters into one job file per pose.

        Resolves every value marked as a pose column against ``poses.df``, merges it into the
        pose's existing job file and writes the result to ``out_dir``.

        Parameters
        ----------
        poses : Poses
            Poses in AlphaFold 3 job JSON format (see :func:`convert_poses_to_localfold_json`).
        out_dir : str
            Where the new job files are written.
        reset_poses : bool, optional
            Point ``poses.df["poses"]`` at the new files.

        Raises
        ------
        KeyError
            If a pose column named in ``poses_cols`` is missing from ``poses.df``.
        TypeError
            If the poses are not job files yet.
        """
        def _parse_dict_for_pose(pose: pd.Series, entity_dict: dict) -> dict:
            """Fill in values from poses.df where the key was marked as a pose column."""
            parsed = {key: (pose[val] if is_pose_col else val) for key, (val, is_pose_col) in entity_dict.items()}
            return {key: val for key, val in parsed.items() if val is not None}

        def _protein_for_pose(pose: pd.Series, entity_dict: dict) -> dict:
            parsed = _parse_dict_for_pose(pose, entity_dict)
            if "unpairedMsa" in parsed:
                parsed["unpairedMsa"] = _read_msa(parsed["unpairedMsa"])
                parsed["pairedMsa"] = ""
            if "modifications" in parsed:
                parsed["modifications"] = _normalize_modifications(parsed["modifications"])
            return parsed

        def _nucleic_for_pose(pose: pd.Series, entity_dict: dict, kind: str) -> dict:
            parsed = _parse_dict_for_pose(pose, entity_dict)
            if "modifications" in parsed:
                parsed["modifications"] = _normalize_modifications(parsed["modifications"], kind=kind)
            if "unpairedMsa" in parsed:
                parsed["unpairedMsa"] = _read_msa(parsed["unpairedMsa"])
            return parsed

        def _template_for_pose(pose: pd.Series, entity_dict: dict) -> tuple[str, dict]:
            parsed = _parse_dict_for_pose(pose, entity_dict)
            template = {"mmcif": _read_mmcif(parsed["template"])}
            for key in ("queryIndices", "templateIndices"):
                if key in parsed:
                    template[key] = list(parsed[key])
            return parsed.get("chain_id"), template

        def _read_mmcif(template: str) -> str:
            if os.path.isfile(template):
                with open(template, "r", encoding="UTF-8") as handle:
                    return handle.read()
            return template

        def _setdefault(container: dict, key: str, value) -> None:
            container.setdefault(key, value)

        # sanity
        if not all(fp.endswith(".json") for fp in poses.poses_list()):
            raise TypeError(
                "Poses must be in AlphaFold 3 job (.json) format. Use "
                "'protflow.tools.localfold.convert_poses_to_localfold_json()' for this!"
            )
        for cols in ([self.poses_msa] if self.poses_msa else []):
            if cols[1]:
                col_in_df(poses.df, cols[0])

        os.makedirs(out_dir, exist_ok=True)

        new_poses = []
        for pose in poses:
            job = localfold_json_reader(pose["poses"])
            _setdefault(job, "sequences", [])
            job.setdefault("dialect", AF3_DIALECT)
            job.setdefault("version", AF3_VERSION)

            # alignments and modifications for the chains that came with the pose
            own_proteins = [entry["protein"] for entry in job["sequences"] if "protein" in entry]
            if self.poses_msa:
                msa = pose[self.poses_msa[0]] if self.poses_msa[1] else self.poses_msa[0]
                for protein in own_proteins:
                    protein["unpairedMsa"] = _read_msa(msa)
                    protein["pairedMsa"] = ""
            for modification in self.poses_modifications:
                for protein in own_proteins:
                    protein.setdefault("modifications", [])
                    protein["modifications"].extend(_normalize_modifications([_parse_dict_for_pose(pose, modification)]))

            # added entities
            for protein in self.proteins:
                job["sequences"].append({"protein": _protein_for_pose(pose, protein)})
            for dna in self.dna:
                job["sequences"].append({"dna": _nucleic_for_pose(pose, dna, "dna")})
            for rna in self.rna:
                job["sequences"].append({"rna": _nucleic_for_pose(pose, rna, "rna")})
            for ligand in self.ligands:
                job["sequences"].append({"ligand": _parse_dict_for_pose(pose, ligand)})

            # templates belong to a protein entity, not to the job
            for template_dict in self.templates:
                chain_id, template = _template_for_pose(pose, template_dict)
                targets = [
                    entry["protein"] for entry in job["sequences"]
                    if "protein" in entry and (chain_id is None or chain_id in _as_ids(entry["protein"].get("id")))
                ]
                if not targets:
                    raise KeyError(f"No protein chain '{chain_id}' in {pose['poses']} to attach a template to.")
                for protein in targets:
                    protein.setdefault("templates", [])
                    protein["templates"].append(template)

            # job-level entries
            for constraint in self.constraints:
                job.setdefault("constraints", [])
                job["constraints"].append({
                    constraint_type: _parse_dict_for_pose(pose, constraint_args)
                    for constraint_type, constraint_args in constraint.items()
                })
            for bond in self.bonded_atom_pairs:
                parsed = _parse_dict_for_pose(pose, bond)
                job.setdefault("bondedAtomPairs", [])
                job["bondedAtomPairs"].append([list(parsed["atom_1"]), list(parsed["atom_2"])])
            if self.user_ccd:
                job["userCCD"] = self.user_ccd

            new_pose_fn = os.path.join(out_dir, os.path.basename(pose["poses"]))
            localfold_json_writer(new_pose_fn, job)
            new_poses.append(new_pose_fn)

        if reset_poses:
            poses.df["poses"] = new_poses
        logging.info(
            f"Finished converting poses to AlphaFold 3 job files based on LocalFoldParams.\n"
            f"Added {len(self.proteins)} proteins, {len(self.ligands)} ligands, {len(self.dna)} DNA molecules, "
            f"and {len(self.rna)} RNA molecules.\nAdded {len(self.constraints)} constraints, "
            f"{len(self.templates)} templates, and {len(self.bonded_atom_pairs)} bonds."
        )


############################################ small helpers ############################################

def _as_ids(id_field) -> list:
    """An AlphaFold 3 ``id`` is one chain id or a list of them; return it as a list."""
    if id_field is None:
        return []
    return list(id_field) if isinstance(id_field, (list, tuple)) else [id_field]


def idx_to_char(idx: int) -> str:
    """
    Convert a 0-based index to letters like Excel columns.
    0 -> 'A', 25 -> 'Z', 26 -> 'AA', 27 -> 'AB', ...
    """
    if not isinstance(idx, int):
        raise TypeError("idx must be an int")
    if idx < 0:
        raise ValueError("idx must be >= 0")

    n = idx + 1
    chars = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def localfold_json_reader(in_path: str) -> dict:
    """Read an AlphaFold 3 job file."""
    with open(in_path, "r", encoding="UTF-8") as handle:
        return json.load(handle)


def localfold_json_writer(out_path: str, job: dict) -> str:
    """Write an AlphaFold 3 job file and return its path."""
    with open(out_path, "w", encoding="UTF-8") as handle:
        json.dump(job, handle, indent=2)
    return out_path
