"""
ProtFlow runner for Boltz.

This module provides a high-level `Boltz` runner that:
(1) prepares Boltz-compatible YAML inputs from sequences or structures,
(2) composes command lines from global and pose-specific options,
(3) distributes inference across available cores via a `JobStarter`,
and (4) aggregates Boltz outputs (confidence, affinity, NPZ artifacts) into a
single score table for downstream orchestration.

The typical workflow is:

1. Ensure paths and environment hooks for Boltz are configured
   (see Notes on `BOLTZ_PATH`, `BOLTZ_PYTHON`, `BOLTZ_PRE_CMD`).
2. Provide inputs as a `Poses` collection (FASTA, PDB/CIF, or already
   Boltz-formatted YAML). If needed, convert to YAML with
   `convert_poses_to_boltz_yaml`.
3. Call `Boltz.run(...)` with command-line `options` and optional
   `pose_options` to fan-out runs.
4. Consume the returned `Poses` object whose `.df` is augmented with a
   per-model score table and file locations of produced artifacts.

Notes
-----
- Configuration keys
  The runner reads its defaults from ProtFlow’s config via:
  `BOLTZ_PATH` (path to the `boltz` CLI entry point or module),
  `BOLTZ_PYTHON` (interpreter used to invoke Boltz), and
  `BOLTZ_PRE_CMD` (shell prefix such as environment activation).
  Use `protflow.config` utilities to set these once per environment.
- MSA handling
  Boltz can run with an empty MSA or fetch MSAs from a server. The runner
  exposes `msa_setting` to steer YAML content (`"empty"` writes `msa: empty`;
  `"server"` omits `msa`), while the CLI switch `--use_msa_server`
  remains the source of truth for server fetching. See
  `Boltz._parse_msa_setting` and `convert_chain_seq_dict_to_yaml_dict`.

Examples
--------
Run Boltz on a batch of structures, writing outputs to a fresh work directory
and collecting scores:

>>> from protflow.runners.boltz import Boltz
>>> from protflow.poses import Poses
>>> poses = Poses(
...     files=["A.pdb", "B.pdb", "C.pdb"],
...     work_dir="work/boltz_demo"
... )
>>> runner = Boltz()  # uses config defaults (BOLTZ_PATH/PYTHON/PRE_CMD)
>>> poses = runner.run(
...     poses=poses,
...     prefix="boltz_run",
...     options="--num_samples 4 --use_msa_server",
...     overwrite=False,
... )
>>> poses.df.columns[:8]  # score columns will include confidence & file paths
...

"""
# generals
import os
import json
import shutil
import logging
import shlex
from multiprocessing import ProcessError
from tempfile import TemporaryDirectory, mkdtemp
from pathlib import Path

# dependencies
import yaml
import pandas as pd

# custom
from ..poses import Poses, get_format
from .. import load_config_path, require_config
from ._colabfold_cuda import _AF3Predictor, _check_fields
from .localfold import _normalize_modifications, _read_msa, localfold_json_writer
from ..jobstarters import JobStarter, split_list
from ..runners import Runner, RunnerOutput, parse_generic_options, options_flags_to_string, prepend_cmd
from ..utils.biopython_tools import load_sequence_from_fasta, get_sequence_from_pose, biopython_load_structure

class Boltz(Runner):
    """
    The Boltz runner prepares inputs (optionally batching by core), assembles Boltz commands,
    dispatches them via a `JobStarter`, and aggregates results into a unified
    score file stored in the run directory.

    Parameters
    ----------
    boltz_path : str, optional
        Executable or module path used with `predict` subcommand.
        If not provided, loaded from `BOLTZ_PATH` in the ProtFlow config.
    boltz_python : str, optional
        Python interpreter used to execute Boltz. Defaults to `BOLTZ_PYTHON`
        from the ProtFlow config.
    pre_cmd : str, optional
        Shell prefix prepended to each command. Use this to activate
        environments or modules (e.g., `conda activate boltz`). If omitted,
        taken from `BOLTZ_PRE_CMD` in the ProtFlow config.
    jobstarter : JobStarter, optional
        Default jobstarter to use if none is provided to `run()`.

    Attributes
    ----------
    name : str
        Fixed runner name: `"Boltz"`.
    index_layers : int
        Number of index layers used when merging outputs (defaults to 2).
    jobstarter : JobStarter or None
        Optional default jobstarter stored on the runner instance.
    boltz_path : str
        Resolved Boltz executable/module path.
    boltz_python : str
        Resolved interpreter path.
    pre_cmd : str
        Resolved shell prefix (may be empty).

    Notes
    -----
    - Score caching
      If a score file already exists for the given `prefix` and format and
      `overwrite` is `False` (and `--override` not present in `options`),
      existing results are returned without re-running Boltz.
    - Batching behavior
      If `pose_options` are *not* provided, inputs are automatically split
      into at most `jobstarter.max_cores` batches to improve throughput.

    Examples
    --------
    Minimal run with default configuration, batched across cores:

    >>> runner = Boltz()
    >>> poses = runner.run(
    ...     poses, prefix="demo",
    ...     options="--num_samples 2 --use_msa_server"
    ... )
    """
    def __init__(self, boltz_path: str = None, boltz_python: str = None, pre_cmd: str = None, jobstarter: JobStarter = None):
        """
        Initialize the Boltz runner and resolve configuration.

        Parameters
        ----------
        boltz_path : str, optional
            Path to the Boltz program or module (with `predict` subcommand).
            Defaults to `BOLTZ_PATH` from ProtFlow config.
        boltz_python : str, optional
            Interpreter to call Boltz with. Defaults to `BOLTZ_PYTHON`.
        pre_cmd : str, optional
            Shell prefix (e.g., environment activation). Defaults to
            `BOLTZ_PRE_CMD`.
        jobstarter : JobStarter, optional
            Default jobstarter to use when `run(jobstarter=None)`.

        Raises
        ------
        KeyError
            If required configuration keys are missing from the ProtFlow config.
        """
        config = require_config()
        self.boltz_path = boltz_path or load_config_path(config, "BOLTZ_PATH")
        self.boltz_python = boltz_python or load_config_path(config, "BOLTZ_PYTHON")
        self.pre_cmd = pre_cmd or load_config_path(config, "BOLTZ_PRE_CMD", is_pre_cmd=True)

        self.name = "Boltz"
        self.index_layers = 2 # boltz can output many samples. We will always add index layers to reduce code complexity
        self.jobstarter = jobstarter

    def __str__(self):
        """
        String representation.

        Returns
        -------
        str
            The literal string ``"Boltz"``.
        """
        return self.name

    def _parse_msa_setting(self, options: str, msa_setting: str) -> str:
        """
        Normalize/resolve the MSA strategy used for YAML generation.

        The runner allows two MSA modes in the produced pose YAMLs:
        - ``"empty"``: write ``msa: empty`` for each chain.
        - ``"server"``: omit ``msa`` and expect the CLI option
          ``--use_msa_server`` to instruct Boltz to fetch MSAs during runtime.

        Resolution order:
        1) If `msa_setting` is provided, it must be one of
           ``{"server", "empty", None}`` and takes precedence.
        2) Otherwise, if `"--use_msa_server"` appears in `options`, return
           ``"server"``.
        3) Else default to ``"empty"``.

        Parameters
        ----------
        options : str
            Command-line options that will be passed to Boltz.
        msa_setting : str
            Desired YAML MSA mode or an empty/None value to auto-detect.

        Returns
        -------
        str
            Either ``"server"`` or ``"empty"``.

        Warns
        -----
        UserWarning
            If `msa_setting == "empty"` while `"--use_msa_server"` is present
            in `options`, since those choices conflict and could surprise
            users at execution time.

        Raises
        ------
        ValueError
            If `msa_setting` is neither ``"server"``, ``"empty"``, nor `None`.
        """
        # raise warning!
        if msa_setting == "empty" and "--use_msa_server" in options:
            logging.warning("msa_setting was set to :empty: while --use_msa_server was in options. This will lead to unexpected behavior.")

        # msa_setting has priority
        if msa_setting:
            allowed_settings = {"server", "empty", None}
            if msa_setting not in allowed_settings:
                raise ValueError(f"paramter :msa_setting: can be only one of {allowed_settings}! Your setting: {msa_setting}")
            return msa_setting

        # check in options
        if "--use_msa_server" in options:
            msa_setting = "server"
        else:
            msa_setting = "empty"
        return msa_setting

    def _parse_options(self, poses: Poses, options: str, pose_options: str|list[str], max_cores: int, out_dir: str, overwrite: bool = False) -> list[str]:
        '''Internal helper to parse options for boltz.
        
        Construct one or more fully-formed option strings for Boltz.

        If `pose_options` are supplied (string or list of strings), the runner
        expands them per input pose. Otherwise, a single options string is
        replicated across batches (up to `max_cores`) to enable parallel runs.

        In all cases, the output directory (`out_dir`) is injected into the
        parsed options, and the presence of `overwrite=True` appends the flag
        `--override` if it was not already present.

        Parameters
        ----------
        poses : Poses
            Input poses collection (used when mapping pose-level options).
        options : str
            Global CLI options (e.g., ``"--num_samples 4 --use_msa_server"``).
        pose_options : str or list of str
            Pose-specific overrides, templated for a given pose (handled by
            `prep_pose_options`). If provided, batching is disabled.
        max_cores : int
            Maximum number of concurrent batches (via `JobStarter`).
        out_dir : str
            Directory where Boltz should write outputs for this run.
        overwrite : bool, optional
            If `True`, ensure `--override` is present in the options.

        Returns
        -------
        list of str
            One options string per Boltz command to be executed.

        Raises
        ------
        ValueError
            If `pose_options` expansion fails or options cannot be parsed.
        '''
        per_job_options = self.prep_pose_options(poses, pose_options) if pose_options else [None] * max_cores
        parsed_options = []
        for index, pose_option in enumerate(per_job_options, start=1):
            opts, flags = parse_generic_options(options, pose_option)
            if overwrite and "override" not in flags:
                flags.append("override")
            # Quote the runner-owned path independently of caller-supplied CLI values.
            opts.pop("out_dir", None)
            cli_options = options_flags_to_string(opts, flags, sep="--")
            output_path = self._job_output_dir(out_dir, index)
            parsed_options.append(f"{cli_options} --out_dir={shlex.quote(output_path)}")
        return parsed_options

    @staticmethod
    def _job_output_dir(out_dir: str, index: int) -> str:
        return out_dir

    @staticmethod
    def _prediction_work_dir(work_dir: str) -> str:
        return work_dir

    @staticmethod
    def _collect_scores(out_dir: str) -> pd.DataFrame:
        return collect_boltz_scores(out_dir)

    def _run_predictions(self, boltz_inputs, parsed_options, jobstarter, work_dir, out_dir) -> pd.DataFrame:
        jobstarter.start(
            cmds=self._write_cmds(boltz_inputs, parsed_options),
            jobname=self.name,
            output_path=work_dir,
        )
        return self._collect_scores(out_dir)

    def _parse_poses(self, poses: Poses, pose_options: str|list[str], work_dir: str, max_cores: int) -> list[str]:
        '''helper function to parse poses for batch processing.

        Determine Boltz input units (per pose vs. per batch subfolder).

        When `pose_options` are provided, Boltz consumes each pose file directly.
        Otherwise, the runner creates up to `max_cores` batch subdirectories
        under ``{work_dir}/batch_inputs/batch_XXXX/`` and copies a partition of
        pose files into each to improve throughput.

        Parameters
        ----------
        poses : Poses
            The input collection (its `.poses_list()` is consulted).
        pose_options : str or list of str
            Presence disables batching; absence enables batching.
        work_dir : str
            Working directory for this run (batch subfolders are created here).
        max_cores : int
            Number of batch buckets to create at most.

        Returns
        -------
        list of str
            Either a list of individual pose file paths or batch directories.
        '''
        if pose_options:
            # parse poses
            boltz_inputs = poses.poses_list()

        else:
             # batch input files into number of maximum specified cores:
            logging.info("Pose options not specified. Running in batch mode.")
            poses_sublists = split_list(poses.poses_list(), n_sublists=max_cores)

            # create input dirs and move sublist input files there
            boltz_inputs = []
            for i, pose_sublist in enumerate(poses_sublists, start=1):
                # create subdir for batched inputs
                subdir_name = os.path.join(work_dir, "batch_inputs", f"batch_{str(i).zfill(4)}")
                os.makedirs(subdir_name, exist_ok=True)

                # copy poses in batch folders
                for pose in pose_sublist:
                    shutil.copy(pose, subdir_name)

                # add to boltz input_list
                boltz_inputs.append(subdir_name)
        return boltz_inputs

    def _write_cmds(self, boltz_inputs: list[str], parsed_options: list[str]) -> list[str]:
        '''
        Compose Boltz command strings from resolved inputs and options.

        Each command is of the form:

        ``{pre_cmd} {boltz_python} {boltz_path} predict {input} {options}``

        Parameters
        ----------
        boltz_inputs : list of str
            Per-command input path (individual YAML or batch directory).
        parsed_options : list of str
            Per-command options string as produced by `_parse_options`.

        Returns
        -------
        list of str
            Shell commands ready to be dispatched via `JobStarter.start()`.
        '''
        cmd_list = [
            f"{self.pre_cmd} {self.boltz_python} {self.boltz_path} predict {input_fn} {parsed_options}".strip()
            for input_fn, parsed_options in zip(boltz_inputs, parsed_options)
        ]
        return cmd_list

    def run(
            self, poses: Poses, prefix: str, jobstarter: JobStarter = None,
            options: str = None, pose_options: str|list[str] = None, params: "BoltzParams" = None,
            overwrite: bool = False, msa_setting: str = ""
        ) -> Poses:
        '''
        Execute Boltz on the given `poses` and collect results.

        The runner prepares inputs (converting to Boltz YAML if needed),
        resolves MSA behavior, optionally augments pose YAMLs using a provided
        `BoltzParams` object, dispatches the commands via `JobStarter`, then
        aggregates prediction confidence/affinity scores and artifact paths
        into a DataFrame saved as ``{prefix}/{name}_scores.{storage_format}``.

        Parameters
        ----------
        poses : Poses
            Input poses. Has to be protflow.poses.Poses class with poses in FASTA, 
            PDB/CIF, or Boltz YAML; if not YAML, they are converted 
            with `convert_poses_to_boltz_yaml`.
        prefix : str
            Run prefix / subdirectory under `poses.work_dir`. 
            Boltz outputs will be stored in {poses.work_dir}/{prefix}/output
        jobstarter : JobStarter, optional
            Overrides the runner’s default jobstarter. If omitted, the runner
            tries, in order: the provided value, the instance default, and
            `poses.default_jobstarter`.
        options : str, optional
            Global CLI options for Boltz (e.g., ``"--num_samples 8"``,
            ``"--use_msa_server"``).
        pose_options : str or list of str, optional
            Pose-specific option template(s); if provided, disables batching.
        params : BoltzParams, optional
            If given, used to *modify* or *extend* per-pose YAMLs (e.g.,
            sequences, ligands, constraints, templates, properties) before
            running. Files are emitted under ``{prefix}/boltz_inputs/``.
        overwrite : bool, optional
            If `True` (or if `--override` is present in `options`), re-run
            even if a scorefile already exists.
        msa_setting : str, optional
            One of ``{"server", "empty", ""}``. Empty/None means auto-resolve
            based on `options` (presence of `--use_msa_server`).

        Returns
        -------
        Poses
            The original `Poses` with results merged and indices layered.
            Artifacts (models, NPZs) are recorded as path columns.

        Raises
        ------
        RuntimeError
            If Boltz finishes without producing any scores.
        TypeError
            If inputs cannot be converted to Boltz YAML (unsupported formats).

        Examples
        --------
        Convert PDBs to YAML, add a ligand, and run with 4 samples per pose:

        >>> from protflow.runners.boltz import Boltz
        >>> from protflow.runners.boltz import BoltzParams
        >>> params = BoltzParams()
        >>> params.add_ligand(ligand="CC(=O)O", id="LIG", ligand_type="smiles")
        >>> runner = Boltz()
        >>> poses = runner.run(
        ...     poses=poses,
        ...     prefix="boltz_with_ligand",
        ...     params=params,
        ...     options="--num_samples 4",
        ...     overwrite=True
        ... )

        Notes
        -----
        - Score caching: if a prior score file exists and neither `overwrite`
          nor `--override` is set, the runner returns cached results to save
          time.
        - Batching: when `pose_options` is absent, inputs are partitioned into
          at most `jobstarter.max_cores` batch folders to parallelize runs.
        - Artifacts: columns like ``plddt_location``, ``pae_location``, and
          ``pde_location`` point to NPZ files produced by Boltz for each model.
        - Override behavior: Boltz Runner sets overwrite=True if --override is specified in options (does not work for pose_options)!
        '''
        # setup runner
        work_dir, jobstarter = self.generic_run_setup(
            poses=poses,
            prefix=prefix,
            jobstarters=[jobstarter, self.jobstarter, poses.default_jobstarter]
        )

        # sanitize
        options = options or ""

        # check for output
        scorefile = os.path.join(work_dir, f"{self.name}_scores.{poses.storage_format}")
        if os.path.isfile(scorefile) and not (overwrite or "--override" in options):
            scores = get_format(scorefile)(scorefile) # loads scorefile DF with correct loading function
            logging.info(f"Found existing scorefile at {scorefile}. Returning {len(scores.index)} poses from previous run without running calculations.")
            return RunnerOutput(poses=poses, results=scores, prefix=prefix, index_layers=self.index_layers).return_poses()

        prediction_dir = self._prediction_work_dir(work_dir)
        boltz_out_dir = os.path.join(prediction_dir, "outputs")
        os.makedirs(boltz_out_dir, exist_ok=True)

        #### write boltz inputs
        # parse msa_setting
        msa_setting = self._parse_msa_setting(options, msa_setting)

        # check if poses are in correct format (yaml) (unless bypass_poses_check)
        if not all(fp.endswith(".yaml") for fp in poses.poses_list()):
            convert_poses_to_boltz_yaml(poses, prefix=f"{prefix}/poses_yaml", msa=msa_setting)

        # if BoltzParams are given, use BoltzParams to generate new poses based on params
        if params:
            boltz_input_dir = os.path.join(work_dir, "boltz_inputs")
            params.generate_yaml_files(poses, boltz_input_dir, default_msa=msa_setting)

        # if pose_options are specified, run as is. Otherwise batch predictions
        boltz_inputs = self._parse_poses(
            poses=poses,
            pose_options=pose_options,
            work_dir=prediction_dir,
            max_cores=jobstarter.max_cores
        )

        parsed_options = self._parse_options(
            poses=poses,
            options=options,
            pose_options=pose_options,
            max_cores=len(boltz_inputs),
            out_dir=boltz_out_dir,
            overwrite=overwrite
        )

        scores = self._run_predictions(boltz_inputs, parsed_options, jobstarter, work_dir, boltz_out_dir)

        # output safety
        if len(scores) == 0:
            raise RuntimeError(f"{self.name} produced no predictions. Check output logs and output directory for error logs: {work_dir}")

        logging.info(f"Saving scores of {self} at {scorefile}")
        self.save_runner_scorefile(scores=scores, scorefile=scorefile)

        # return outputs
        logging.info(f"{self} finished. Returning {len(scores.index)} poses.")
        return RunnerOutput(poses=poses, results=scores, prefix=prefix, index_layers=self.index_layers).return_poses()


class Boltz2Anthropic(Boltz):
    """Run the uplifting Boltz-2 kit with the same inputs and run options as Boltz.

    Set ``BOLTZ2_ANTHROPIC_PATH`` to the executable ``boltz2/run.sh`` or
    installed ``boltz2-opt``. Use ``BOLTZ2_ANTHROPIC_PRE_CMD`` for environment
    setup. Both settings can also be supplied as constructor arguments.
    Pass kit settings such as ``--mode exact --seeds 1,2`` via ``run(options=...)``.

    Incomplete input/seed ensembles get one retry in fresh workers. A stage
    writes its score cache only when every requested ensemble is complete.
    """

    def __init__(self, boltz_path: str = None, pre_cmd: str = None, jobstarter: JobStarter = None):
        config = require_config()
        self.boltz_path = boltz_path or load_config_path(config, "BOLTZ2_ANTHROPIC_PATH")
        self.pre_cmd = load_config_path(config, "BOLTZ2_ANTHROPIC_PRE_CMD", is_pre_cmd=True) if pre_cmd is None else pre_cmd
        self.name = "Boltz2Anthropic"
        self.index_layers = 2
        self.jobstarter = jobstarter

    @staticmethod
    def _prediction_work_dir(work_dir: str) -> str:
        # A retry can change the batches, seeds or sample count. Keep its inputs
        # and outputs separate from earlier predictions and their cached paths.
        return mkdtemp(prefix="prediction_", dir=work_dir)

    @staticmethod
    def _job_output_dir(out_dir: str, index: int) -> str:
        # Each kit process writes fixed-name worker logs and manifests.
        return os.path.join(out_dir, f"job_{index:04d}")

    def _write_cmds(self, boltz_inputs: list[str], parsed_options: list[str]) -> list[str]:
        launcher = shlex.quote(str(self.boltz_path))
        cmds = [
            f"{launcher} pred {options} --input {shlex.quote(input_path)}"
            for input_path, options in zip(boltz_inputs, parsed_options)
        ]
        return prepend_cmd(cmds, self.pre_cmd) if self.pre_cmd else cmds

    @staticmethod
    def _collect_scores(out_dir: str) -> pd.DataFrame:
        return collect_boltz2_anthropic_scores(out_dir)

    def _run_predictions(self, boltz_inputs, parsed_options, jobstarter, work_dir, out_dir) -> pd.DataFrame:
        # A subclass with its own output layout also owns its collection policy.
        if self._collect_scores is not Boltz2Anthropic._collect_scores:
            return super()._run_predictions(boltz_inputs, parsed_options, jobstarter, work_dir, out_dir)

        jobs = [_Boltz2PredictionJob(path, options) for path, options in zip(boltz_inputs, parsed_options, strict=True)]
        self._dispatch_predictions(jobs, jobstarter, self.name, work_dir)
        ensembles = {}
        retries = {}
        retry_dir = Path(out_dir).parent / "retry_outputs"
        for job in jobs:
            for source, seed, rows in job.collect_ensembles():
                key = (source, seed)
                ensembles[key] = rows
                if not rows:
                    target = self._job_output_dir(str(retry_dir), len(retries) + 1)
                    retries[key] = job.retry(source, seed, target)

        if retries:
            retry_dir.mkdir()
            logging.warning("%s retrying %d incomplete input/seed ensembles in fresh workers. See %s",
                            self.name, len(retries), retry_dir)
            self._dispatch_predictions(list(retries.values()), jobstarter, f"{self.name}_retry", str(retry_dir))
            for key, job in retries.items():
                (_, _, rows), = job.collect_ensembles()
                ensembles[key] = rows

        incomplete = [f"{source.stem} (seed {seed})" for (source, seed), rows in ensembles.items() if not rows]
        if incomplete:
            examples = ", ".join(incomplete[:10])
            raise ProcessError(
                f"{self.name} still has {len(incomplete)} incomplete input/seed ensembles after retry: "
                f"{examples}. See {work_dir} for logs and {retry_dir} for retry outputs."
            )
        return pd.DataFrame([row for rows in ensembles.values() for row in rows])

    def _dispatch_predictions(self, jobs, jobstarter, jobname, work_dir):
        commands = self._write_cmds([str(job.input_path) for job in jobs], [job.options for job in jobs])
        scripts = []
        for directory in {job.status_path.parent for job in jobs}:
            directory.mkdir(exist_ok=True)
        for job, command in zip(jobs, commands, strict=True):
            # Keep launcher failures from stopping LocalJobStarter before it has
            # dispatched the other jobs. Save the original status alongside the job.
            script = job.status_path.with_suffix(".sh")
            script.write_text(
                f'set +e\n( {command} )\nrc=$?\n'
                f'printf "%s\\n" "$rc" > {shlex.quote(str(job.status_path))}\n',
                encoding="utf-8",
            )
            scripts.append(f"bash {shlex.quote(str(script))}")
        jobstarter.start(cmds=scripts, jobname=jobname, output_path=work_dir)
        for job in jobs:
            job.check_status()

    def save_runner_scorefile(self, scores: pd.DataFrame, scorefile: str) -> None:
        scorefile = Path(scorefile)
        with TemporaryDirectory(dir=scorefile.parent) as staging_dir:
            staged_scorefile = Path(staging_dir) / scorefile.name
            super().save_runner_scorefile(scores, str(staged_scorefile))
            staged_scorefile.replace(scorefile)


class _Boltz2PredictionJob:
    """A kit command and the ensembles it is expected to write."""

    def __init__(self, input_path: str, options: str):
        self.input_path = Path(input_path)
        self.options = options
        self.settings, self.flags = parse_generic_options(options, None)
        self.out_dir = Path(shlex.split(self.settings["out_dir"])[0])
        self.status_path = self.out_dir.parent / ".launcher" / f"{self.out_dir.name}.exitcode"
        seed_list = shlex.split(self.settings.get("seeds", self.settings.get("seed", "0")))[0]
        self.seeds = sorted({int(seed) for seed in seed_list.replace(";", ",").split(",") if seed.strip()})
        self.samples = int(shlex.split(self.settings.get("diffusion_samples", "1"))[0])
        if not self.seeds or self.samples < 1:
            raise ValueError("Boltz2Anthropic requires a nonempty seed list and a positive diffusion sample count.")
        self.artifacts = ("plddt",) + tuple(
            kind for kind in ("pae", "pde") if f"write_full_{kind}" in self.flags
        )
        self.stock_predictions = self.out_dir / f"boltz_results_{self.input_path.stem}" / "predictions"

    def check_status(self) -> None:
        try:
            status = int(self.status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ProcessError(f"No valid Boltz exit status at {self.status_path}. Check job logs.") from exc
        # 3 can be a post-prediction optimization report or a preflight refusal.
        # The latter does not produce prediction directories and should fail fast.
        if status == 3 and ((self.out_dir / "by_seed").is_dir() or self.stock_predictions.is_dir()):
            logging.warning("Boltz exited with code 3 for %s. Checking prediction files.", self.out_dir)
        elif status not in (0, 1, 137):
            raise ProcessError(
                f"Boltz exited with code {status} for {self.input_path}. "
                f"Check job logs for {self.out_dir}."
            )

    def retry(self, source: Path, seed: int, out_dir: str) -> "_Boltz2PredictionJob":
        settings = {**self.settings, "out_dir": shlex.quote(out_dir)}
        if "seeds" in settings:
            settings["seeds"] = str(seed)
        # The optimized writer leaves a stock-style staging directory named for
        # the pose. Use a distinct batch name, as in the original batch launch.
        target = Path(out_dir)
        batch_name = "batch" if source.stem != "batch" else "retry_batch"
        batch_dir = target.parent.parent / "retry_inputs" / target.name / batch_name
        batch_dir.mkdir(parents=True)
        shutil.copy(source, batch_dir)
        return _Boltz2PredictionJob(str(batch_dir), options_flags_to_string(settings, self.flags))

    def collect_ensembles(self):
        sources = sorted(self.input_path.glob("*.yaml")) if self.input_path.is_dir() else [self.input_path]
        stock_layout = len(self.seeds) == 1 and self.stock_predictions.is_dir()
        for source in sources:
            name = source.stem
            properties = (boltz_yaml_reader(source) or {}).get("properties") or []
            affinity = any(
                str(key).lower() == "affinity" for entry in properties if isinstance(entry, dict) for key in entry
            )
            for seed in self.seeds:
                model_dir = self.out_dir / "by_seed" / name / f"s{seed}"
                written_seed = seed
                if stock_layout:
                    model_dir = self.stock_predictions / name
                    written_seed = None
                rows = _complete_boltz_ensemble(model_dir, name, written_seed, self.samples, self.artifacts, affinity)
                yield source, seed, rows


def convert_poses_to_boltz_yaml(poses: Poses, prefix: str, msa: str = None, overwrite: bool = True, reset_poses: bool = True) -> None:
    """For now, this only reads the protein sequence, not anything else (no ligand support).

    Convert input poses to Boltz-compatible YAMLs.

    Creates one YAML per pose under ``{poses.work_dir}/{prefix}``, encoding chain
    sequences (and MSA choice) for Boltz. Optionally updates ``poses.df["poses"]``
    to point to the newly created YAMLs.

    Parameters
    ----------
    poses : Poses
        Input poses (protflow.poses.Poses class); poses must be in FASTA/PDB/CIF format poses table.
    prefix : str
        Subdirectory name under ``poses.work_dir`` where YAMLs are written.
    msa : str or None
        One of ``"server"``, ``"empty"``, or a path to a custom ``.a3m`` file.
        ``"server"`` omits MSA entries and expects Boltz to fetch MSAs.
    overwrite : bool, optional
        If ``True``, existing YAMLs for the same prefix are replaced.
    reset_poses : bool, optional
        If ``True``, replace the ``poses`` column with YAML paths.

    Returns
    -------
    None

    Raises
    ------
    KeyError
        If the output columns for this prefix already exist in ``poses.df``.
    ValueError
        If ``msa`` is neither ``"server"``, ``"empty"``, a valid path, nor ``None``.

    Examples
    --------
    >>> convert_poses_to_boltz_yaml(poses, prefix="boltz_inputs", msa="empty")
    >>> convert_poses_to_boltz_yaml(poses, prefix="boltz_inputs_srv", msa="server", reset_poses=False)

    Notes
    -----
    - The function is sequence-centric (ligands/templates/properties are handled later via :class:`BoltzParams`).
    """
    def _check_prefix(poses, prefix):
        if f"{prefix}_location" in poses.df.columns or f"{prefix}_description" in poses.df.columns:
            raise KeyError(f"Column {prefix} found in Poses DataFrame! Pick different Prefix!")

    def _determine_split_char(seq: str) -> str:
        return ":" if ":" in seq else "/"

    # create output folder
    out_dir = os.path.join(os.path.abspath(poses.work_dir), prefix)
    os.makedirs(out_dir, exist_ok=True)

    # check if outputs already exist:
    out_fn_list = [
        os.path.join(out_dir, os.path.splitext(os.path.basename(pose))[0] + ".yaml") # replaces file-extension with .yaml
        for pose in poses.poses_list()
    ] # create new output names

    if all(os.path.isfile(out_fn) for out_fn in out_fn_list) and not overwrite:
        logging.info(f"Boltz yaml files exist at {out_dir}. Skipping creation to save time.")

        # set new poses and exit
        if reset_poses:
            poses.df["poses"] = out_fn_list
        return None

    # sanity
    _check_prefix(poses, prefix)

    # get sequence from poses, this differs depending on which type of pose we have (.fasta or .pdb/.cif).
    if all(pose.endswith((".fa", ".fas", ".fasta")) for pose in poses.poses_list()):
        # load raw sequences
        sequences = [str(load_sequence_from_fasta(pose, return_multiple_entries=False).seq) for pose in poses.poses_list()]

        # assign chain IDs for sequences (start with [A -> Z], then [AA -> ZZ]):
        sequence_dict_list = [{idx_to_char(i): chain_seq for i, chain_seq in enumerate(seq.split(_determine_split_char(seq)))} for seq in sequences]

    elif all(pose.endswith((".pdb", "cif")) for pose in poses.poses_list()):
        sequence_dict_list = [get_sequence_from_pose(biopython_load_structure(pose), with_chains=True) for pose in poses.poses_list()]
    else:
        raise TypeError("Boltz only supports files in .pdb, .cif, or .fa format!")

    # now convert pose-level lists to valid boltz yamls. [{chain: seq, ...}, ...] -> [boltz-yaml-formatted-pose, ...]
    pose_yamls_raw = [convert_chain_seq_dict_to_yaml_dict(pose_dict, msa=msa, ignore_nonexistent_msa_file=True) for pose_dict in sequence_dict_list]

    # now create boltz pose_yamls
    boltz_pose_yamls = [
        {"sequences": [{"protein": chain_dict} for chain_dict in pose_yaml]}
        for pose_yaml in pose_yamls_raw
    ]

    # store yamls
    for pose_yaml, out_fn in zip(boltz_pose_yamls, out_fn_list):
        boltz_yaml_writer(out_fn, pose_yaml)

    # set new poses
    if reset_poses:
        poses.df["poses"] = out_fn_list
    return None

def _normalize_boltz_msa_for_yaml(msa: str|bool|None, ignore_nonexistent_msa_file: bool = False, default_msa: str|None = None) -> str|None:
    """Return the Boltz YAML value for an MSA setting, or None to omit it."""
    if msa is False and default_msa is not None:
        msa = default_msa

    match msa:
        case "server":
            return None
        case "empty" | "auto" | None | False | "":
            return "empty"
        case str():
            if not os.path.isfile(msa) and not ignore_nonexistent_msa_file:
                raise FileNotFoundError(f"Specified MSA file not found: {msa}")
            return msa
        case _:
            raise ValueError(f"Not allowed: {msa}. Either provide a path to an existing MSA, None, 'server' (to get msa from msa-server), or 'empty'.")

def edit_boltz_yaml(*args, **kwargs) -> None:
    """
    Placeholder for future YAML editing utilities.

    Raises
    ------
    NotImplementedError
        Always raised; function is a stub.
    """
    raise NotImplementedError

class BoltzParams:
    """
    Builder for per-pose Boltz YAML content.

    Collects entries for proteins, nucleic acids, ligands, constraints,
    templates, and arbitrary properties. Each field value can be provided
    either as a *literal* or as a reference to a column in ``poses.df``.
    Column-referenced values are marked by passing their keys via
    ``poses_cols`` and are resolved at YAML generation time.

    Notes
    -----
    - Each added entity is stored internally and later rendered into
      the final YAML structure via :meth:`generate_yaml_files`.
    - For sequence modifications, use a list of dicts with at least
      ``{"position": <int>, "ccd": <str>}``.
    """
    def __init__(self):
        """
        Initialize an empty parameter collection.

        The instance accumulates lists:
        ``proteins``, ``dna``, ``rna``, ``ligands``, ``constraints``,
        ``templates``, and ``properties``—all of which are reflected
        into the resulting YAML during :meth:`generate_yaml_files`.
        """
        self.proteins = []
        self.dna = []
        self.rna = []
        self.ligands = []
        self.constraints = []
        self.templates = []
        self.properties = []
        self.poses_msa = None
        self.poses_modifications = []

    def _check_modifications_format(self, modifications) -> list[dict]|None:
        """
        Validate the format of residue modifications.

        Parameters
        ----------
        modifications : list[dict] or None
            A list of dicts with keys like ``"position"`` (int) and ``"ccd"`` (str),
            e.g. ``[{"position": 42, "ccd": "MSE"}]``; or ``None``.

        Returns
        -------
        list[dict] or None
            The validated list (or ``None``) for downstream use.

        Raises
        ------
        ValueError
            If ``modifications`` is not a list of dicts.
        KeyError
            If any dict lacks required keys such as ``"position"`` or ``"ccd"``.
        """
        if modifications is None:
            return None
        if not (isinstance(modifications, list) and all(isinstance(elem, dict) for elem in modifications)):
            raise ValueError(f':modifications: parameter has to be in format [{"position": RES_IDX, "ccd": CCD}, ...]. modifications: {modifications}')
        for mod in modifications:
            if "position" not in mod or "ccd" not in mod:
                raise KeyError(f'One of your modifications is missing a "ccd" or "position" key. :modifications: parameter has to be in format: [{"position": RES_IDX, "ccd": CCD}, ...]. culprit: {mod}')
        return modifications

    def add_protein(self, sequence: str, id: str|list[str], msa: str|bool = False, modifications: list[dict]|str = None, cyclic: bool = False, poses_cols: list[str] = None) -> None: # pylint: disable=W0622 ## we adhere to Boltz naming convention here, so id overwrite will be ignored in the sake of user experience.
        '''Helper to add protein entry.

        Parameters
        ----------
        sequence : str
            Amino-acid sequence; may be a literal or a column name (see Notes).
        id : str or list[str]
            Chain ID(s) to use in the YAML; may be literal or a column name.
        modifications : list[dict] or None, optional
            Per-residue modifications (see :meth:`_check_modifications_format`).
            e.g. [{"position": RES_IDX, "ccd": CCD}, ...] (can also be a string
            pointing to a column in poses.df that contains the modifications dicts)
        cyclic : bool, optional
            Whether the peptide is cyclic.
        poses_cols : list[str], optional
            Keys that should be **read from** ``poses.df`` instead of used literally,
            e.g. ``["sequence", "id", "modifications"]``.

        Returns
        -------
        None

        Examples
        --------
        >>> bp.add_protein(sequence="ACDE...", id="A")
        >>> bp.add_protein(sequence="seq_col", id="chain_id_col", poses_cols=["sequence", "id"])

        Notes
        -----
        Any key named in ``poses_cols`` is treated as a reference to a column in
        the current pose row when rendering YAML.
        '''
        # instantiate default value
        poses_cols = poses_cols or []

        # compile protein dict in BoltzParams representation.
        protein_dict = {
            "id": id,
            "sequence": sequence,
            "msa": msa,
            "modifications": modifications if "modifications" in poses_cols else self._check_modifications_format(modifications),
            "cyclic": cyclic
        }
        protein_dict = {key: (val, key in poses_cols) for key, val in protein_dict.items()} # wrap in poses_cols flag!

        # add proteins entry to BoltzParams instance.
        self.proteins.append(protein_dict)

    def add_dna(self, sequence: str, id: str|list[str], modifications: list[dict] = None, cyclic: bool = False, poses_cols: list[str] = None) -> None: # pylint: disable=W0622 ## we adhere to Boltz naming convention here, so id overwrite will be ignored in the sake of user experience.
        """
        Add a DNA entry.

        Parameters
        ----------
        sequence : str
            Nucleotide sequence (literal or column name).
        id : str or list[str]
            Identifier(s) for the DNA entry.
        modifications : list[dict] or None, optional
            Residue-level modifications for DNA.
        cyclic : bool, optional
            Whether the polymer is cyclic.
        poses_cols : list[str], optional
            Keys to interpret as column names in ``poses.df``.

        Returns
        -------
        None
        """
        # instantiate default value
        poses_cols = poses_cols or []

        # compile dna dict in BoltzParams representation
        dna_dict = {
            "id": id,
            "sequence": sequence,
            "modifications": modifications if "modifications" in poses_cols else self._check_modifications_format(modifications),
            "cyclic": cyclic
        }
        dna_dict = {key: (val, key in poses_cols) for key, val in dna_dict.items()} # wrap in poses_cols!

        # add dna entry to BoltzParams instance
        self.dna.append(dna_dict)

    def add_rna(self, sequence: str, id: str|list[str], modifications: list[dict] = None, cyclic: bool = False, poses_cols: list[str] = None) -> None: # pylint: disable=W0622 ## we adhere to Boltz naming convention here, so id overwrite will be ignored in the sake of user experience.
        """
        Add an RNA entry.

        Parameters
        ----------
        sequence : str
            Nucleotide sequence (literal or column name).
        id : str or list[str]
            Identifier(s) for the RNA entry.
        modifications : list[dict] or None, optional
            Residue-level modifications for RNA.
        cyclic : bool, optional
            Whether the polymer is cyclic.
        poses_cols : list[str], optional
            Keys to interpret as column names in ``poses.df``.

        Returns
        -------
        None
        """
        # instantiate default value
        poses_cols = poses_cols or []

        # compile dna dict in BoltzParams representation
        rna_dict = {
            "id": id,
            "sequence": sequence,
            "modifications": modifications if "modifications" in poses_cols else self._check_modifications_format(modifications),
            "cyclic": cyclic
        }
        rna_dict = {key: (val, key in poses_cols) for key, val in rna_dict.items()} # wrap in poses_cols!

        # add rna entry to BoltzParams instance
        self.rna.append(rna_dict)

    def add_ligand(self, ligand: str, id: str|list[str], ligand_type: str = "smiles", poses_cols: list[str] = None) -> None: # pylint: disable=W0622 ## we adhere to Boltz naming convention here, so id overwrite will be ignored in the sake of user experience.
        """
        Add a ligand entry.

        Parameters
        ----------
        ligand : str
            The ligand specification. For ``ligand_type="smiles"``, provide a SMILES;
            for ``"ccd"``, provide an RCSB CCD ID.
        id : str or list[str]
            Ligand ID(s) in the output YAML.
        ligand_type : {"smiles", "ccd"}
            How to interpret ``ligand``.
        poses_cols : list[str], optional
            Keys (e.g., ``["ligand", "id"]``) to read from ``poses.df``.
            ``"ligand_type"`` is not supported as a pose-column.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``"ligand_type"`` is included in ``poses_cols``.
        """
        # instantiate default value
        poses_cols = poses_cols or []

        # sanity
        if "ligand_type" in poses_cols:
            raise ValueError("We are sorry, but ligand_type is not yet supported in 'poses_cols'.")

        # verify ligand type
        if ligand_type.lower() not in {"smiles", "ccd"}:
            raise ValueError(f"Parameter :ligand_type: can be only one of {{'smiles', 'ccd'}}. ligand_type: {ligand_type}")

        # compile ligand dict in BoltzParams representation
        ligand_dict = {
            "id": (id, "id" in poses_cols),
            ligand_type.lower(): (ligand, "ligand" in poses_cols),
        }

        # add ligands entry to BoltzParams instance
        self.ligands.append(ligand_dict)

    def add_constraint(self, constraint_type: str, poses_cols: list[str] = None, **kwargs) -> None:
        """
        Add a geometric or pocket constraint.

        Parameters
        ----------
        constraint_type : str
            One of typical types such as ``"bond"``, ``"angle"``, ``"dihedral"``,
            ``"contact"``, or ``"pocket"`` (see Notes for expected fields).
        poses_cols : list[str], optional
            Keys in ``kwargs`` that should be read from ``poses.df``.
        **kwargs
            Constraint parameters (literal values or column names if listed
            in ``poses_cols``).

        Returns
        -------
        None

        Examples
        --------
        Contact constraint between two tokens:
        >>> bp.add_constraint(
        ...     "contact",
        ...     token1=["A", 42], token2=["B", "CA"], max_distance=6.0
        ... )

        Notes
        -----
        - ``bond/angle/dihedral`` expect standard token lists like
          ``["CHAIN", RES_IDX/ATOM_NAME]``.
        - ``pocket`` typically expects a ``binder`` (chain) and a list of
          pocket ``contacts`` plus an optional ``max_distance``.
        """
        if constraint_type.lower() not in {"bond", "pocket", "contact"}:
            raise ValueError(f"Parameter :constraint_type: has to be one of {'bond', 'pocket', 'contact'}, your constraint_type: {constraint_type}")

        # instantiate default value
        poses_cols = poses_cols or []

        # wrap keys for constraints in poses_cols flags:
        processed_kwargs = {key: (val, key in poses_cols) for key, val in kwargs.items()}

        # create dictionary that stores constraints and their kwargs.
        constraint_dict = {constraint_type.lower(): dict(processed_kwargs)}

        # add constraint entry to BoltzParams instance
        self.constraints.append(constraint_dict)

    def add_template(self, template: str, template_type: str, poses_cols: list[str] = None, **kwargs) -> None:
        '''
        Add a structural template.
        In ``**kwargs``, add the parameters of the given template that you want to use. 


        Parameters
        ----------
        template : str
            Path or identifier of the template (literal or column name).
        template_type : {"pdb", "cif"}
            Template format.
        poses_cols : list[str], optional
            Keys (including any in ``kwargs``) to be read from ``poses.df``.
        **kwargs
            Additional template parameters supported by Boltz (e.g., chain
            selection, residue ranges).

        Returns
        -------
        None

        See the original Boltz documentation for details: https://github.com/jwohlwend/boltz/blob/main/docs/prediction.md      
        '''
        if template_type.lower() not in {"cif", "pdb"}:
            raise ValueError(f"Parameter :template_type: can only be one of {{'cif', 'pdb'}}, your template_type: {template_type}")

        # instantiate default value
        poses_cols = poses_cols or []

        # wrap keys for templates in poses_cols flags
        processed_kwargs = {key: (val, key in poses_cols) for key, val in kwargs.items()}

        # create dictionary that stores constraints and their kwargs:
        templates_dict = {template_type.lower(): (template, "template" in poses_cols), **processed_kwargs}
        self.templates.append(templates_dict)

    def add_property(self, property_type: str, poses_cols: list[str] = None, **kwargs) -> None:
        """
        Attach arbitrary key–value properties to the YAML.

        Parameters
        ----------
        property_type : str
            A top-level property category (e.g., ``"inference"``).
        poses_cols : list[str], optional
            Keys in ``kwargs`` that should be read from ``poses.df``.
        **kwargs
            Property payload (literal values or column names if listed
            in ``poses_cols``).

        Returns
        -------
        None

        Examples
        --------
        >>> BoltzParams.add_property('affinity', binder="binder_chain_col", poses_cols=["binder"])
        >>> BoltzParams.add_property('affinity', binder="B")
        """
        supported_properties = {"affinity"}
        if property_type not in supported_properties:
            raise ValueError(f"property {property_type} not supported. Supported properties: {supported_properties}")

        # parse poses cols
        poses_cols = poses_cols or []

        # process property kwargs
        processed_kwargs = {key: (val, key in poses_cols) for key, val in kwargs.items()}

        property_dict = {property_type: processed_kwargs}
        self.properties.append(property_dict)

    def add_poses_MSA(self, msa: str, poses_cols: list = None):
        """
        Adds MSAs to Boltz input poses. The same MSA will be used for each chain in the input pose! If this is not desired,
        use single chain poses as input and add additional chains (with separate MSAs) via :add_protein:!

        Parameters
        ----------
        msa : str
            Path to an MSA in a3m-format (literal or poses.df column name) (e.g., ``"mmseqs_a3m_path"``).
        poses_cols : list[str], optional
            Keys in that should be read from ``poses.df``.


        Returns
        -------
        None

        Examples
        --------
        >>> BoltzParams.add_poses_MSA(msa='mmseqs_a3m_path', poses_cols=['msa'])
        >>> BoltzParams.add_poses_MSA(msa='path/to/single/msa.a3m')
        """
        poses_cols = poses_cols or []
        self.poses_msa = (msa, "msa" in poses_cols)

    def add_poses_modification(self, position: str, ccd: str, poses_cols: list = None):
        """
        Adds modifications to Boltz input poses. The same modification will be used for each chain in the input pose! If this is not desired,
        use single chain poses as input and add additional chains (with separate modifications) via :add_protein:!

        Parameters
        ----------
        position : str
            Index of residue that should be modified (starting from 1). Literal or poses.df column name. (e.g., ``17``).
        ccd : str
            CCD code of the modified residue (currently supported only for CCD ligands). Literal or poses.df column name.
        poses_cols : list[str], optional
            Keys in that should be read from ``poses.df``.


        Returns
        -------
        None

        Examples
        --------
        >>> BoltzParams.add_poses_modification(position='modification_idx', ccd='SEP', poses_cols=['position'])
        >>> BoltzParams.add_poses_modification(position='17', ccd='SEP')
        """
        self.poses_modifications.append({"position": (position, "position" in poses_cols), "ccd": (ccd, "ccd" in poses_cols)})

    def generate_yaml_files(self, poses: Poses, out_dir: str, reset_poses: bool = True, default_msa: str|None = None) -> None:
        '''Converts poses into new .yaml files at 'prefix' based on current paramters.
        or: render accumulated parameters into per-pose YAML files.

        Resolves all values that were marked as pose-columns against
        ``poses.df`` and writes one YAML per pose into ``out_dir``.
        Optionally updates ``poses.df["poses"]`` to point to the new files.

        Parameters
        ----------
        poses : Poses
            Poses whose table provides column values for pose-bound fields.
        out_dir : str
            Output directory where YAML files are written.
        reset_poses : bool, optional
            If ``True``, replace the ``poses`` column with the new YAML paths.
        default_msa : str, optional
            MSA mode to use for added proteins whose ``msa`` value is left as
            the ``add_protein`` default. ``"server"`` omits the YAML field.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If a requested pose-column is missing from ``poses.df``.
        '''
        def _parse_dict_for_pose(pose: pd.Series, entity_dict: dict) -> dict:
            '''Fills in values from pose.df if values have "pose_col" set to true.'''
            parsed_dict = {
                key: pose[val] if is_pose_col else val # selects value from pose.df if pose_col was specified.
                for key, (val, is_pose_col) in entity_dict.items()
            }
            return {key: val for key, val in parsed_dict.items() if val is not None}

        def _parse_protein_dict_for_pose(pose: pd.Series, entity_dict: dict) -> dict:
            parsed_dict = _parse_dict_for_pose(pose, entity_dict)
            msa_val = _normalize_boltz_msa_for_yaml(parsed_dict.pop("msa", False), default_msa=default_msa)
            if msa_val is not None:
                parsed_dict["msa"] = msa_val
            return parsed_dict

        def _add_key_if_not_there(input_dict, key, value) -> None:
            '''Adds {key: value} into 'input_dict' if 'key' is not yet in 'input_dict'.'''
            if key not in input_dict:
                input_dict[key] = value

        # sanity
        if not all(fp.endswith(".yaml") for fp in poses.poses_list()):
            raise TypeError("Poses must be in boltz-compatible .yaml format. Use the function 'protflow.tools.boltz.convert_poses_to_boltz_yaml()' for this!")

        # create output dir
        os.makedirs(out_dir, exist_ok=True)

        # operate per-pose
        # add proteins, dna, rna, and ligands to sequences entry:
        new_poses = []
        for pose in poses:
            # read pose yaml
            pose_yaml = boltz_yaml_reader(pose["poses"])
            #print(pose_yaml)
            
            # add msas to input poses
            if self.poses_msa:
                for entity in pose_yaml["sequences"]:
                    if "protein" in entity:
                        entity["protein"]["msa"] = pose[self.poses_msa[0]] if self.poses_msa[1] else self.poses_msa[0]

            # add modifications to input poses
            for mod in self.poses_modifications:
                for entity in pose_yaml["sequences"]:
                    if "protein" in entity:
                        _add_key_if_not_there(entity["protein"], "modifications", [])
                        entity["protein"]["modifications"].append(_parse_dict_for_pose(pose, mod))

            # add sequences
            for protein_dict in self.proteins:
                _add_key_if_not_there(pose_yaml, "sequences", [])
                pose_yaml["sequences"].append({"protein": _parse_protein_dict_for_pose(pose, protein_dict)})

            for dna_dict in self.dna:
                pose_yaml["sequences"].append({"dna": _parse_dict_for_pose(pose, dna_dict)})

            for rna_dict in self.rna:
                pose_yaml["sequences"].append({"rna": _parse_dict_for_pose(pose, rna_dict)})

            for ligand_dict in self.ligands:
                pose_yaml["sequences"].append({"ligand": _parse_dict_for_pose(pose, ligand_dict)})

            # add constraints (constraints are in different format than proteins/dna/rna/ligand)
            for constraint_dict in self.constraints:
                _add_key_if_not_there(pose_yaml, "constraints", [])
                pose_yaml["constraints"].append({cst_type: _parse_dict_for_pose(pose, cst_dict) for cst_type, cst_dict in constraint_dict.items()})

            # add templates
            for template_dict in self.templates:
                _add_key_if_not_there(pose_yaml, "templates", [])
                pose_yaml["templates"].append(_parse_dict_for_pose(pose, template_dict))

            # add properties
            for property_dict in self.properties:
                _add_key_if_not_there(pose_yaml, "properties", [])
                pose_yaml["properties"].append({property_type: _parse_dict_for_pose(pose, property_args) for property_type, property_args in property_dict.items()})

            # write output
            new_pose_fn = os.path.join(out_dir, os.path.basename(pose["poses"]))
            boltz_yaml_writer(new_pose_fn, pose_yaml)

            # add new filename to new_poses list for integration into poses later
            new_poses.append(new_pose_fn)

        # set new poses
        if reset_poses:
            poses.df["poses"] = new_poses
        logging.info(f"Finished converting poses to .yaml files based on BoltzParams.\nAdded {len(self.proteins)} proteins, {len(self.ligands)} ligands, {len(self.dna)} DNA molecules, and {len(self.rna)} RNA molecules.\nAdded {len(self.constraints)} constraints, {len(self.templates)} templates, and {len(self.properties)} properties.")

def convert_chain_seq_dict_to_yaml_dict(chain_seq_dict: dict[str,str], msa: str|None = None, ignore_nonexistent_msa_file: bool = False) -> list[dict[str,str]]:
    '''
    Converts dictionary that contains {chain: seq, ...} into boltz-compatible protein entries {}.
    When msa is set to 'server', the function omits the MSA field (use option --use_msa_server!).

    Convert a chain→sequence mapping into Boltz YAML "protein" entries.

    Parameters
    ----------
    chain_seq_dict : dict[str, str]
        Mapping from chain ID to amino-acid sequence.
    msa : {"server", "empty", "auto"} or str or None, optional
        If ``"server"`` → omit ``msa`` per chain. If
        ``"empty"/"auto"/None`` → write ``"msa": "empty"`` per chain.
        If a string path → use it as the MSA file for all chains (exists unless
        ``ignore_nonexistent_msa_file=True``).
    ignore_nonexistent_msa_file : bool, optional
        If ``True``, skip the existence check for the path given in ``msa``.

    Returns
    -------
    list of dict
        One dict per chain with keys ``id`` and ``sequence``; ``msa`` is included
        unless server-side MSA generation is requested.

    Raises
    ------
    FileNotFoundError
        If ``msa`` is a path that does not exist and ``ignore_nonexistent_msa_file`` is ``False``.
    ValueError
        If ``msa`` is not one of the accepted values.

    Examples
    --------
    >>> convert_chain_seq_dict_to_yaml_dict({"A": "ACDE", "B": "FGHI"}, msa="empty")
    [{'id': 'A', 'sequence': 'ACDE', 'msa': 'empty'}, {'id': 'B', 'sequence': 'FGHI', 'msa': 'empty'}]
    '''
    # create protein yaml for each chain.
    msa_val = _normalize_boltz_msa_for_yaml(msa, ignore_nonexistent_msa_file=ignore_nonexistent_msa_file)
    protein_yaml = []
    for chain, seq in chain_seq_dict.items():
        chain_yaml = {
            "id": chain,
            "sequence": seq,
        }
        if msa_val is not None:
            chain_yaml["msa"] = msa_val
        protein_yaml.append(chain_yaml)
    return protein_yaml

def _folders_in_dir(dir_path: str) -> list:
    '''finds and returns all folders in :dir_path: that don't start with a . (hidden folders).'''
    dir_path = Path(dir_path)
    # Note: if this causes issues in the future with random folders, add an additional check for the subdirectory
    # to contain at least a file with f'{parent_folder_name}_model_0.{"cif" or "pdb"}'
    return_dirs = [p for p in dir_path.iterdir() if p.is_dir() and not p.name.startswith(".")] # exclude hidden folders
    return return_dirs

def _read_boltz_confidence_file(fp: str) -> pd.Series:
    '''Reads boltz confidence output file.'''
    with open(fp, 'r', encoding="UTF-8") as f:
        scores_dict = json.load(f)
    if not isinstance(scores_dict, dict) or not scores_dict:
        raise ValueError(f"No Boltz scores in {fp}")
    return pd.Series(scores_dict)

def _boltz_model_scores(model_dir: Path, name: str):
    """Yield the stock model, confidence, affinity and artifact fields for one input."""
    affinity_path = model_dir / f"affinity_{name}.json"
    affinity = _read_boltz_confidence_file(affinity_path) if affinity_path.is_file() else None
    for model in sorted(model_dir.iterdir()):
        if model.suffix not in (".cif", ".pdb") or not model.stem.startswith(f"{name}_model_"):
            continue
        rank = int(model.stem.removeprefix(f"{name}_model_"))
        scores = _read_boltz_confidence_file(model_dir / f"confidence_{name}_model_{rank}.json")
        scores["description"] = model.stem
        scores["location"] = str(model)
        if affinity is not None:
            scores = pd.concat([scores, affinity])
        for header in ("plddt", "pae", "pde"):
            scores[f"{header}_location"] = str(model_dir / f"{header}_{name}_model_{rank}.npz")
        yield model, rank, scores


def _seed_qualified_scores(model: Path, name: str, seed: int, rank: int, scores: pd.Series) -> pd.Series:
    location = model.with_name(f"{name}_s{seed}_{rank}{model.suffix}")
    if not location.is_symlink() or location.readlink() != Path(model.name):
        location.symlink_to(model.name)
    scores["seed"] = seed
    scores["model_rank"] = rank
    scores["description"] = location.stem
    scores["location"] = str(location)
    return scores


def _complete_boltz_ensemble(model_dir: Path, name: str, seed: int | None, samples: int,
                             artifacts: tuple[str, ...], affinity: bool) -> list[pd.Series]:
    """Return a whole ranked ensemble or leave the entire unit for retry."""
    try:
        if affinity and not (model_dir / f"affinity_{name}.json").is_file():
            raise FileNotFoundError(f"Missing affinity scores for {name}")
        models = list(_boltz_model_scores(model_dir, name))
        if len(models) != samples or {rank for _, rank, _ in models} != set(range(samples)):
            raise ValueError(f"Expected model ranks 0 through {samples - 1}")
        for model, _, scores in models:
            for path in (model, *(Path(scores[f"{kind}_location"]) for kind in artifacts)):
                if path.stat().st_size == 0:
                    raise ValueError(f"Empty output file {path.name}")
    except (OSError, ValueError) as exc:
        logging.info("Incomplete Boltz ensemble at %s (%s)", model_dir, exc)
        return []
    if seed is None:
        return [scores for _, _, scores in models]
    return [_seed_qualified_scores(model, name, seed, rank, scores) for model, rank, scores in models]


def collect_boltz_scores(boltz_output_dir: str) -> pd.DataFrame:
    """
    Aggregate per-model Boltz outputs into a Pandas DataFrame.

    Expects the Boltz output layout:
    ``{boltz_output_dir}/{input}/predictions/{pose}/`` containing:
    - structure files: ``{pose}_model_*.cif`` or ``.pdb``
    - confidence JSONs: ``confidence_{pose}_model_{i}.json``
    - optional affinity JSON: ``affinity_{pose}.json``
    - NPZ artifacts per model: ``plddt_*``, ``pae_*``, ``pde_*``

    Parameters
    ----------
    boltz_output_dir : str
        Top-level directory passed to Boltz via ``--out_dir``.

    Returns
    -------
    pandas.DataFrame
        One row per model with at least:
        ``description``, ``location``, and paths for
        ``plddt_location``, ``pae_location``, ``pde_location``; plus all JSON keys.

    Notes
    -----
    The ``description`` column is ``{pose}_model_{rank}`` and ``location`` points
    to the corresponding ``.pdb/.cif`` model file. :contentReference[oaicite:3]{index=3}
    """
    return pd.DataFrame([
        scores
        for batch in _folders_in_dir(boltz_output_dir)
        for model_dir in _folders_in_dir(batch / "predictions")
        for _, _, scores in _boltz_model_scores(model_dir, model_dir.name)
    ])


def collect_boltz2_anthropic_scores(boltz_output_dir: str) -> pd.DataFrame:
    """Collect optimized and stock-mode predictions from the kit's per-job directories.

    Optimized model paths point to seed-qualified sibling links. Their basenames
    are unique across seeds and strip back to the input pose in two index layers.
    This scans one raw output directory. Use the runner's score cache to get the
    validated result across the original jobs and any retries.
    """
    rows = []
    for job_dir in sorted(Path(boltz_output_dir).glob("job_*")):
        for seed_dir in sorted(job_dir.glob("by_seed/*/s*")):
            name = seed_dir.parent.name
            seed = int(seed_dir.name[1:])
            rows.extend(
                _seed_qualified_scores(model, name, seed, rank, scores)
                for model, rank, scores in _boltz_model_scores(seed_dir, name)
            )

        for model_dir in sorted(job_dir.glob("boltz_results_*/predictions/*")):
            if model_dir.is_dir():
                rows.extend(scores for _, _, scores in _boltz_model_scores(model_dir, model_dir.name))
    return pd.DataFrame(rows)


def idx_to_char(idx: int) -> str:
    """
    Convert a 0-based index to letters like Excel columns.
    0 -> 'A', 25 -> 'Z', 26 -> 'AA', 27 -> 'AB', ...
    """
    if not isinstance(idx, int):
        raise TypeError("idx must be an int")
    if idx < 0:
        raise ValueError("idx must be >= 0")

    n = idx + 1  # shift to 1-based index
    chars = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord('A') + rem))
    return ''.join(reversed(chars))

# --- flow-style helper for specific sequences ---
class FlowSeq(list):
    """
    Marker list that forces YAML *flow style*.

    When dumped with :class:`MyDumper`, lists of this type are emitted as
    ``[a, b, c]`` on one line rather than block style. Used to keep compact
    representations for IDs and token tuples in Boltz YAMLs. :contentReference[oaicite:4]{index=4}
    """
    pass # pylint: disable=W0107

def _flow_seq_representer(dumper, data):
    return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)

class MyDumper(yaml.SafeDumper):
    """YAML dumper enabling flow-style emission for :class:`FlowSeq`."""
    pass # pylint: disable=W0107

# write class that autodetects lists in yaml and converts them into flow stuff
def _process_boltz_yaml_for_output(boltz_yaml: dict) -> dict:
    '''This is now a manually done function which is annoying. Try to convert this with patterns later.'''
    # fix id entries in the same line, e.g.: 'id: [A, B]'
    for sequence_entry in boltz_yaml.get("sequences", []):
        (_, entity_dict), = sequence_entry.items()
        if "id" in entity_dict and isinstance(entity_dict["id"], list):
            entity_dict["id"] = FlowSeq(entity_dict["id"])

    # same for constraint entries
    for constraint_entry in boltz_yaml.get("constraints", []):
        (constraint_type, constraint_dict), = constraint_entry.items()
        if constraint_type == "bond":
            constraint_dict["atom1"] = FlowSeq(constraint_dict["atom1"])
            constraint_dict["atom2"] = FlowSeq(constraint_dict["atom2"])
        if constraint_type == "pocket":
            constraint_dict["contacts"] = FlowSeq(constraint_dict["contacts"])
        if constraint_type == "contact":
            constraint_dict["token1"] = FlowSeq(constraint_dict["token1"])
            constraint_dict["token2"] = FlowSeq(constraint_dict["token2"])

    # same for template entries (specifying ID's usually happens in lists if multiple IDs are specified)
    for template_entry in boltz_yaml.get("constraints", []):
        for template_key in template_entry:
            if isinstance(template_entry[template_key], list):
                template_entry[template_key] = FlowSeq(template_entry[template_key])

    return boltz_yaml

def boltz_yaml_writer(out_path: str, boltz_yaml: dict) -> None:
    """
    Write a Boltz YAML document to disk (pretty, stable layout).

    Parameters
    ----------
    out_path : str
        Output ``.yaml`` path.
    boltz_yaml : dict
        YAML document to write (will be processed for flow-style lists).

    Returns
    -------
    None
    """
    MyDumper.add_representer(FlowSeq, _flow_seq_representer)
    processed_yaml = _process_boltz_yaml_for_output(boltz_yaml)
    with open(out_path, 'w', encoding="UTF-8") as f:
        yaml.dump(
            processed_yaml, f, Dumper=MyDumper,
            sort_keys=False,
            default_flow_style=False,
            indent=2, width=10**9,
            allow_unicode=True
        )

def boltz_yaml_reader(in_path: str) -> dict:
    """
    Read a Boltz YAML file into a Python dictionary.

    Parameters
    ----------
    in_path : str
        Path to a ``.yaml`` file.

    Returns
    -------
    dict
        Parsed YAML document.
    """
    with open(in_path, 'r', encoding="UTF-8") as f:
        out_dict = yaml.safe_load(f)
    return out_dict


def _boltz_job(data, name, base):
    """Translate the supported Boltz YAML fields into a single AF3 job."""
    _check_fields(data, {"version", "sequences", "constraints"}, "Boltz YAML")
    job = {"name": name, "dialect": "alphafold3", "version": 4, "sequences": []}
    for entry in data["sequences"]:
        (kind, fields), = entry.items()
        if kind == "ligand":
            _check_fields(fields, {"id", "ccd", "smiles"}, "ligand")
            entity = dict(fields)
            if "ccd" in entity:
                entity["ccdCodes"] = [entity.pop("ccd")]
        elif kind in ("protein", "dna", "rna"):
            _check_fields(fields, {"id", "sequence", "modifications", "msa", "cyclic"}, kind)
            if fields.get("cyclic"):
                raise ValueError(f"Unsupported cyclic {kind}")
            entity = {"id": fields["id"], "sequence": fields["sequence"]}
            if fields.get("modifications"):
                entity["modifications"] = _normalize_modifications(fields["modifications"], kind)
            msa = fields.get("msa")
            if msa and msa != "empty":
                if kind != "protein" or msa == "server":
                    raise ValueError("Expected a local protein A3M. Set msa_setting='server' for remote search.")
                entity["unpairedMsa"] = _read_msa(str(base / msa))
                entity["pairedMsa"] = ""
        else:
            raise ValueError(f"Unsupported Boltz entity: {kind}")
        job["sequences"].append({kind: entity})

    for constraint in data.get("constraints", []):
        (kind, fields), = constraint.items()
        if kind == "bond":
            _check_fields(fields, {"atom1", "atom2"}, "bond")
            job.setdefault("bondedAtomPairs", []).append([fields["atom1"], fields["atom2"]])
        elif kind in ("contact", "pocket"):
            keys = {"token1", "token2"} if kind == "contact" else {"binder", "contacts"}
            _check_fields(fields, keys | {"max_distance"}, kind)
            converted = {key: fields[key] for key in keys}
            if "max_distance" in fields:
                converted["maxDistance"] = fields["max_distance"]
            job.setdefault("constraints", []).append({kind: converted})
        else:
            raise ValueError(f"Unsupported Boltz constraint: {kind}")
    return job


class _BoltzInputPredictor(_AF3Predictor):
    """Share Boltz YAML and BoltzParams support with Mol-1."""

    def _prepare_inputs(self, poses, directory, params, json_column):
        yaml_input = not json_column and all(p.endswith((".yaml", ".yml")) for p in poses.poses_list())
        if not yaml_input and not isinstance(params, BoltzParams):
            return super()._prepare_inputs(poses, directory, params, json_column)
        if json_column or (params is not None and not isinstance(params, BoltzParams)):
            raise ValueError("Use BoltzParams with YAML, FASTA or structure poses, and LocalFoldParams with JSON")
        if not yaml_input:
            convert_poses_to_boltz_yaml(poses, prefix=str(directory / "yaml"))
        sources = [Path(p) for p in poses.poses_list()]
        if params:
            # BoltzParams expects .yaml. Retain the source directory for relative MSA paths.
            staged = directory / "staged_yaml"
            staged.mkdir()
            paths = []
            for i, source in enumerate(sources):
                data = boltz_yaml_reader(source)
                for entry in data["sequences"]:
                    protein = entry.get("protein", {})
                    if protein.get("msa") and protein["msa"] != "empty":
                        protein["msa"] = str(source.parent / protein["msa"])
                target = staged / f"{i}.yaml"
                boltz_yaml_writer(target, data)
                paths.append(str(target))
            poses.df["poses"] = paths
            params.generate_yaml_files(poses, str(directory / "params"))

        inputs = directory / "inputs"
        inputs.mkdir()
        paths = []
        for i, (source, pose) in enumerate(zip(sources, poses)):
            data = boltz_yaml_reader(pose["poses"])
            base = Path.cwd() if params else source.parent
            job = _boltz_job(data, pose["poses_description"], base)
            paths.append(localfold_json_writer(str(inputs / f"{i}.json"), job))
        poses.df["poses"] = paths


class Boltz2Cuda(_BoltzInputPredictor):
    """Run Boltz-2 with cf-af3 using Boltz YAML, BoltzParams or LocalFold inputs."""

    model = "boltz2"
