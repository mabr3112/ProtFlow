"""Shared execution and scoring for model-specific LocalFold runners."""
from collections import defaultdict
from copy import copy
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shlex
from tempfile import mkdtemp

import pandas as pd

from .. import get_config, load_config_path, require_config
from ..jobstarters import JobStarter
from ..poses import Poses
from ..runners import RunnerOutput
from .localfold import (
    RUNNER_OWNED_OPTIONS, LocalFold, LocalFoldParams, _flatten_summary, _parse_msa_setting,
    convert_poses_to_localfold_json, localfold_json_reader, localfold_json_writer,
)


def _options(text):
    """Parse both --key=value and --key value without passing shell fragments to jobs."""
    words = shlex.split(text or "")
    result = {}
    while words:
        word = words.pop(0)
        if not word.startswith("--") or "\n" in word:
            raise ValueError(f"Expected a CUDA option, got {word!r}")
        key, sep, value = word[2:].partition("=")
        if not sep:
            value = words.pop(0) if words and not words[0].startswith("--") else None
        if key in RUNNER_OWNED_OPTIONS:
            raise ValueError(f"--{key} is set by the runner")
        if not key or key in result or (value is not None and "\n" in value):
            raise ValueError(f"Invalid or duplicate option {word!r}")
        result[key] = value
    return result


def _seeds(job, opts, seeds, default):
    """Repeated seeds would overwrite the same output."""
    sources = [value for value in (job.get("modelSeeds"), seeds) if value is not None]
    for key in ("seed", "seeds"):
        if key in opts:
            value = opts.pop(key)
            if not value or (key == "seed" and "," in value):
                raise ValueError(f"Invalid --{key}")
            sources.append(value.split(","))
    if len(sources) > 1:
        raise ValueError("Specify seeds only once, via modelSeeds, seeds=, --seed or --seeds")
    values = sources[0] if sources else [default]
    if not isinstance(values, (list, tuple)) or not values or not all(str(s).isdecimal() for s in values):
        raise ValueError("Expected a nonempty list of non-negative integer seeds")
    result = tuple(map(int, values))
    if len(set(result)) != len(result) or max(result) >= 2**64:
        raise ValueError("Seeds must be distinct unsigned 64-bit integers")
    return result


def _positive(value, name):
    if not str(value).isdecimal() or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _job_dict(value):
    """Allow a single-record JSON array without discarding other records."""
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, dict) or not value.get("sequences"):
        raise ValueError("Expected one job with nonempty sequences per pose")
    return value


def _check_fields(record, allowed, context):
    unknown = set(record) - set(allowed)
    if unknown:
        raise ValueError(f"Unsupported {context} fields: {', '.join(sorted(unknown))}")


@dataclass(frozen=True)
class _Fold:
    """One native output stem, which can represent an entire AF3 ensemble."""
    parent: str
    job: Path
    out: Path
    model: str
    options: str
    seeds: tuple[int, ...]
    samples: int = 1

    def results(self):
        """Use full-precision CSV scores and skip the additional best-sample copy."""
        if len(self.seeds) * self.samples == 1:
            yield self.out, self.seeds[0], 0, None
            return
        csv_path = self.out.with_name(self.out.stem + "_ranking_scores.csv")
        if not csv_path.is_file():
            raise ValueError(f"Missing ensemble rankings: {csv_path}")
        expected = {(seed, i) for seed in self.seeds for i in range(self.samples)}
        with csv_path.open(encoding="utf-8", newline="") as stream:
            for record in csv.DictReader(stream):
                seed, sample = int(record["seed"]), int(record["sample"])
                score = float(record["ranking_score"])
                if (seed, sample) not in expected or not math.isfinite(score):
                    raise ValueError(f"Duplicate or invalid result in {csv_path}: {record}")
                expected.remove((seed, sample))
                tag = f"_seed{seed}" if len(self.seeds) > 1 else ""
                path = self.out.with_stem(f"{self.out.stem}{tag}_sample{sample}")
                yield path, seed, sample, score
        if expected:
            raise ValueError(f"Missing seed/sample pairs in {csv_path}: {sorted(expected)}")


def _read_result(fold, path, seed, sample, score, collect_confidences):
    """Validate all three artifacts before publishing any pose or score cache."""
    summary = path.with_name(path.stem + "_summary_confidences.json")
    details = path.with_name(path.stem + "_confidences.json")
    for artifact in (path, summary, details):
        if not artifact.is_file() or not artifact.stat().st_size:
            raise ValueError(f"Missing or empty prediction file: {artifact}")
    row = _flatten_summary(localfold_json_reader(summary))
    if not all(math.isfinite(row[key]) for key in ("ptm", "mean_plddt")):
        raise ValueError(f"Invalid confidence scores in {summary}")
    confidences = localfold_json_reader(details)
    if not isinstance(confidences, dict) or not confidences.get("pae") or not confidences.get("atom_plddts"):
        raise ValueError(f"Invalid confidences in {details}")
    if collect_confidences:
        row.update(confidences)
    if score is not None:
        row["ranking_score"] = score
    row.update(input_description=fold.parent, model=fold.model, seed=seed, sample=sample,
               raw_location=str(path), input_json=str(fold.job), confidences_location=str(details),
               summary_confidences_location=str(summary))
    for key, suffix in (("ranking_scores", "_ranking_scores.csv"), ("msa", ".a3m"), ("relaxed", "_relaxed.pdb")):
        artifact = fold.out.with_name(fold.out.stem + suffix)
        row[key + "_location"] = str(artifact) if artifact.is_file() else None
    return row


def collect_scores(folds, directory, collect_confidences, top_n, per_seed):
    """Rank verified results within each input and publish one index layer."""
    groups = defaultdict(list)
    for fold in folds:
        for result in fold.results():
            row = _read_result(fold, *result, collect_confidences)
            if not per_seed:  # AF2 has no native ranking_score
                if fold.model.endswith("_multimer_v3"):
                    if row.get("iptm") is None or not math.isfinite(row["iptm"]):
                        raise ValueError(f"Missing multimer ipTM for {fold.parent}")
                    row["ranking_score"] = 0.8 * row["iptm"] + 0.2 * row["ptm"]
                else:
                    row["ranking_score"] = row["mean_plddt"] / 100
            if not math.isfinite(row["ranking_score"]):
                raise ValueError(f"Invalid ranking score for {fold.parent}")
            groups[fold.parent].append(row)

    directory.mkdir()
    scores = []
    for parent, rows in groups.items():
        counts = defaultdict(int)
        rank = 0
        for row in sorted(rows, key=lambda r: -r["ranking_score"]):
            key = row["seed"] if per_seed else parent
            if top_n and counts[key] >= top_n:
                continue
            counts[key] += 1
            rank += 1
            raw = Path(row["raw_location"])
            link = directory / f"{parent}_{rank:04d}{raw.suffix}"
            link.symlink_to(os.path.relpath(raw, directory))
            row.update(model_rank=rank, location=str(link), description=link.stem)
            scores.append(row)
    return pd.DataFrame(scores)


class _CudaRunner(LocalFold):
    """Reuse LocalFold's input writers, model checks and batch dispatch."""

    binary_name = "cf-af3"

    def __init__(self, bin_path=None, jobstarter: JobStarter = None, *, localfold_dir=None,
                 weights_dir=None, pre_cmd=None):
        config = get_config()
        if bin_path and localfold_dir:
            raise ValueError("Choose either bin_path or localfold_dir")
        if not bin_path:
            directory = localfold_dir or load_config_path(require_config(), "LOCALFOLD_DIR")
            bin_path = Path(directory) / self.binary_name
        binary = Path(bin_path).expanduser().absolute()
        if not binary.is_file():
            raise FileNotFoundError(binary)
        if not os.access(binary, os.X_OK):
            raise PermissionError(f"Not executable: {binary}")
        self.bin_path = str(binary)
        self.localfold_dir = str(binary.parent)
        self.weights_dir = weights_dir or getattr(config, "LOCALFOLD_WEIGHTS_DIR", "")
        self.pre_cmd = getattr(config, "LOCALFOLD_PRE_CMD", "") if pre_cmd is None else pre_cmd
        self.jobstarter = jobstarter
        self.name = type(self).__name__
        self.index_layers = 1

    def _convert_job(self, job, base):
        return job

    def _prepare_inputs(self, poses, directory, params, json_column):
        if json_column or all(Path(p).suffix == ".json" for p in poses.poses_list()):
            inputs = directory / "inputs"
            inputs.mkdir()
            paths = []
            for index, value in enumerate(poses.df[json_column or "poses"]):
                base = Path.cwd()
                if isinstance(value, (str, Path)):
                    path = Path(value)
                    value, base = localfold_json_reader(path), path.parent
                job = self._convert_job(_job_dict(value), base)
                paths.append(localfold_json_writer(str(inputs / f"{index}.json"), job))
            poses.df["poses"] = paths
        else:
            convert_poses_to_localfold_json(poses, prefix=str(directory / "inputs"))
        if params is not None:
            if not isinstance(params, LocalFoldParams):
                raise TypeError("Expected LocalFoldParams")
            params.generate_json_files(poses, str(directory / "params"))

    def _commands(self, folds, directory, batch, max_cores):
        """Only jobs with identical process-wide flags may share a batch."""
        groups = defaultdict(list)
        for fold in folds:
            groups[fold.options].append((str(fold.out), str(fold.job)))
        cmds = []
        for i, (options, jobs) in enumerate(groups.items()):
            files = None
            if batch and len(jobs) > 1 and "--gpus=" not in options:
                files = self._write_batch_files(jobs, str(directory / f"batch_{i}"), max_cores)
            cmds.extend(self._write_cmds(shlex.quote(self.bin_path), jobs, [options] * len(files or jobs), files))
        return cmds

    def _predict(self, poses, prefix, *, jobstarter, options, pose_options, params, overwrite, msa_setting,
                 json_column, seeds, output_format, batch, collect_confidences, top_n, models=None):
        work, starter = self.generic_run_setup(poses, prefix, [jobstarter, self.jobstarter, poses.default_jobstarter])
        scorefile = Path(work) / f"{self.name}_scores.{poses.storage_format}"
        cached = self.check_for_existing_scorefile(str(scorefile), overwrite)
        if cached is not None:
            return RunnerOutput(poses, cached, prefix, self.index_layers).return_poses()

        if top_n is not None:
            top_n = _positive(top_n, "top N")
        names = poses.df["poses_description"]
        if names.empty or not names.is_unique or any(not name or Path(name).name != name for name in names):
            raise ValueError("Expected nonempty, unique pose basenames")
        # Input writers replace 'poses' in place. Keep the caller's dataframe intact on failure.
        search = _parse_msa_setting(msa_setting, self.model)
        per_pose = self.prep_pose_options(poses, pose_options)
        staged = copy(poses)
        staged.df = poses.df.copy()
        attempt = Path(mkdtemp(prefix="prediction_", dir=work))
        self._prepare_inputs(staged, attempt, params, json_column)
        global_opts = _options(options)
        folds = []
        for pose, overrides in zip(staged, per_pose, strict=True):
            path = Path(pose["poses"])
            job = _job_dict(localfold_json_reader(path))
            opts = global_opts | _options(overrides)
            if self.weights_dir:
                opts.setdefault("weights-dir", str(self.weights_dir))
            if search:
                opts["search"] = None
            self.check_jobs_for_model([str(path)], self.model)
            for model, flags, job_seeds, samples in self._variants(job, opts, seeds, models, path):
                args = [f"--{k}" if v is None else f"--{k}={v}" for k, v in sorted(flags.items())]
                args.append(f"--model={model}")
                out = attempt / f"fold_{len(folds):06d}.{output_format}"
                folds.append(_Fold(pose["poses_description"], path, out, model, shlex.join(args), job_seeds, samples))

        starter.start(cmds=self._commands(folds, attempt, batch, starter.max_cores),
                      jobname=self.name, output_path=str(attempt))
        scores = collect_scores(folds, attempt / "ranked", collect_confidences, top_n,
                                per_seed=self.binary_name == "cf-af3")
        temporary = attempt / scorefile.name
        self.save_runner_scorefile(scores, str(temporary))
        temporary.replace(scorefile)
        return RunnerOutput(poses, scores, prefix, self.index_layers).return_poses()


class _AF3Predictor(_CudaRunner):
    """One fixed cf-af3 model with a Boltz-compatible calling convention."""

    def _variants(self, job, opts, seeds, models, path):
        if self.model == "chai1" and "gpus" in opts:
            raise ValueError("Chai-1 does not support --gpus")
        default = 5 if "af3-defaults" in opts or ("defaults" in opts and self.model != "boltz2") else 1
        samples = _positive(opts.get("samples", default), "samples")
        job_seeds = _seeds(job, opts, seeds, 42)
        opts["seeds"] = ",".join(map(str, job_seeds))
        yield self.model, opts, job_seeds, samples

    def run(self, poses: Poses, prefix: str, jobstarter: JobStarter = None, options: str = None,
            pose_options: str | list[str] = None, params=None, overwrite: bool = False,
            msa_setting: str = "empty", *, json_column: str = None, seeds: list[int] = None,
            output_format: str = "cif", batch: bool = True, collect_confidences: bool = False,
            return_top_n_models: int = None) -> Poses:
        """Predict each pose, returning all samples or the top N per seed.

        Pass native CUDA flags in options and overrides as a list or dataframe
        column in pose_options. json_column accepts job paths or dictionaries.
        Use seeds or the job's modelSeeds. Only request msa_setting="server"
        if sending sequences to an alignment server is acceptable. Set
        collect_confidences to load detailed matrices into the dataframe.
        """
        fmt = output_format.lstrip(".")
        if fmt not in ("pdb", "cif"):
            raise ValueError("output_format must be pdb or cif")
        return self._predict(
            poses, prefix, jobstarter=jobstarter, options=options, pose_options=pose_options, params=params,
            overwrite=overwrite, msa_setting=msa_setting, json_column=json_column, seeds=seeds,
            output_format=fmt, batch=batch, collect_confidences=collect_confidences, top_n=return_top_n_models,
        )
