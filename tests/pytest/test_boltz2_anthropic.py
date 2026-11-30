"""Exercise both Boltz output layouts without loading a prediction model."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from protflow.jobstarters import LocalJobStarter
from protflow.poses import Poses
from protflow.tools import Boltz, Boltz2Anthropic
from protflow.tools.boltz import collect_boltz2_anthropic_scores


@pytest.fixture
def runner(tmp_path, monkeypatch):
    launcher = tmp_path / "test kit"
    launcher.write_text("""#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

assert os.environ["KIT_TEST"] == "ready"
parser = argparse.ArgumentParser()
parser.add_argument("verb", choices=["pred"])
parser.add_argument("--input", required=True, type=Path)
parser.add_argument("--out_dir", required=True, type=Path)
parser.add_argument("--mode", default="fast")
parser.add_argument("--seeds")
parser.add_argument("--seed", default="0")
parser.add_argument("--diffusion_samples", type=int, default=1)
parser.add_argument("--override", action="store_true")
parser.add_argument("--write_full_pae", action="store_true")
args = parser.parse_args()
case = os.environ.get("KIT_TEST_CASE", "")
retry = args.out_dir.parent.name == "retry_outputs"
args.out_dir.mkdir(parents=True, exist_ok=False)
if case == "bad-options":
    raise SystemExit(2)
if case == "preflight":
    raise SystemExit(3)
inputs = args.input.glob("*.yaml") if args.input.is_dir() else [args.input]
units = []
status = 3 if case == "complete-exit-3" else 0
for source in inputs:
    name = source.stem
    for seed in (args.seeds or args.seed).replace(";", ",").split(","):
        units.append([name, seed])
        if args.mode == "off":
            dest = args.out_dir / f"boltz_results_{args.input.stem}" / "predictions" / name
            suffix = "pdb"
        else:
            dest = args.out_dir / "by_seed" / name / f"s{seed}"
            suffix = "cif"
            if case == "partial":
                # The optimized worker leaves this empty directory after moving the models.
                (args.out_dir / f"boltz_results_{name}" / "predictions" / name).mkdir(parents=True, exist_ok=True)
        dest.mkdir(parents=True)
        (dest / f"affinity_{name}.json").write_text('{"affinity_pred_value": 2.0}')
        for rank in range(args.diffusion_samples):
            model = f"{name}_model_{rank}"
            (dest / f"{model}.{suffix}").write_text(f"{name} {seed} {rank}")
            (dest / f"confidence_{model}.json").write_text('{"ptm": 0.75}')
            (dest / f"plddt_{model}.npz").write_text("array")
            if args.write_full_pae:
                (dest / f"pae_{model}.npz").write_text("array")
        if name == "first_pose" and seed == "5" and (not retry or case == "still-fails"):
            if case in ("partial", "still-fails"):
                (dest / f"{name}_model_{args.diffusion_samples - 1}.{suffix}").unlink()
                status = 1
            elif case == "missing-affinity":
                (dest / f"affinity_{name}.json").unlink()
            elif case == "broken-confidence":
                (dest / f"confidence_{name}_model_0.json").write_text("{")
                status = 3
            elif case == "missing-pae":
                (dest / f"pae_{name}_model_0.npz").unlink()
        if case == "stock-retry" and name == "first_pose" and not retry:
            (dest / f"plddt_{name}_model_0.npz").unlink()
            status = 1
(args.out_dir / "units.json").write_text(json.dumps(units))
raise SystemExit(status)
""")
    launcher.chmod(0o755)
    config = SimpleNamespace(BOLTZ2_ANTHROPIC_PATH=str(launcher),
                             BOLTZ2_ANTHROPIC_PRE_CMD="export KIT_TEST=ready")
    monkeypatch.setattr("protflow.tools.boltz.require_config", lambda: config)
    return Boltz2Anthropic(jobstarter=LocalJobStarter(max_cores=2))


def test_batched_multiseed_run_cache_and_overwrite(tmp_path, runner):
    paths = []
    for name in ("first_pose", "second", "third"):
        path = tmp_path / f"{name}.yaml"
        path.write_text("sequences: []")
        paths.append(str(path))
    work_dir = str(tmp_path / "work dir")
    result = runner.run(Poses(paths, work_dir=work_dir), "fold", options="--seeds 2,5 --diffusion_samples 2")

    assert len(result) == 12
    assert result.df["poses_description"].is_unique
    assert set(result.df["fold_seed"]) == {2, 5}
    assert set(result.df["fold_model_rank"]) == {0, 1}
    for row in result.df.itertuples():
        name = Path(row.input_poses).stem
        location = Path(row.poses)
        assert location.stem == row.poses_description == f"{name}_s{row.fold_seed}_{row.fold_model_rank}"
        assert location.read_text() == f"{name} {row.fold_seed} {row.fold_model_rank}"
        assert Path(row.fold_plddt_location).is_file()
        assert row.fold_ptm == 0.75 and row.fold_affinity_pred_value == 2.0

    output, = (Path(work_dir) / "fold").glob("prediction_*/outputs")
    assert len(list(output.glob("job_*"))) == 2
    assert len(collect_boltz2_anthropic_scores(output)) == 12
    cached = runner.run(Poses(paths, work_dir=work_dir), "fold")
    assert cached.poses_list() == result.poses_list()
    assert list((Path(work_dir) / "fold").glob("prediction_*/outputs")) == [output]

    poses = Poses(paths[:2], work_dir=work_dir)
    poses.df["kit_options"] = ["--mode off", "--mode fast --seeds 9"]
    rerun = runner.run(poses, "fold", pose_options="kit_options", overwrite=True)
    assert rerun.df["poses_description"].tolist() == ["first_pose_model_0", "second_s9_0"]
    assert Path(rerun.poses_list()[0]).suffix == ".pdb"
    assert all(Path(path).is_file() for path in cached.poses_list())


def test_stock_runner_still_collects_stock_layout(tmp_path):
    dest = tmp_path / "boltz_results_batch" / "predictions" / "first_pose"
    dest.mkdir(parents=True)
    model = dest / "first_pose_model_0.pdb"
    model.touch()
    (dest / "confidence_first_pose_model_0.json").write_text(json.dumps({"ptm": 0.9}))
    row, = Boltz._collect_scores(str(tmp_path)).to_dict("records")
    assert row["description"] == model.stem
    assert row["location"] == str(model)
    assert row["ptm"] == 0.9
    assert row["pae_location"] == str(dest / "pae_first_pose_model_0.npz")


def test_complete_outputs_survive_exit_3(tmp_path, runner, monkeypatch):
    monkeypatch.setenv("KIT_TEST_CASE", "complete-exit-3")
    source = tmp_path / "first_pose.yaml"
    source.write_text("sequences: []")
    result = runner.run(Poses([str(source)], work_dir=str(tmp_path)), "fold")
    assert len(result) == 1
    assert not list((tmp_path / "fold").glob("prediction_*/retry_outputs"))


@pytest.mark.parametrize("case", ["partial", "missing-affinity", "broken-confidence", "missing-pae"])
def test_retry_only_incomplete_ensemble(tmp_path, runner, monkeypatch, case):
    monkeypatch.setenv("KIT_TEST_CASE", case)
    paths = []
    for name in ("first_pose", "second", "third", "fourth", "fifth"):
        path = tmp_path / f"{name}.yaml"
        path.write_text("sequences: []\nproperties:\n  - affinity: {binder: B}\n")
        paths.append(str(path))
    work_dir = tmp_path / "work dir"
    # One local slot exercises the failure that used to prevent later launches.
    jobstarter = LocalJobStarter(max_cores=1)
    monkeypatch.setattr(runner, "_parse_poses", lambda poses, pose_options, work_dir, max_cores:
                        Boltz._parse_poses(runner, poses, pose_options, work_dir, 2))
    result = runner.run(
        Poses(paths, work_dir=str(work_dir)), "fold", jobstarter=jobstarter,
        options="--seeds '2;5' --diffusion_samples 2 --write_full_pae",
    )

    assert len(result) == 20
    assert result.df["poses_description"].is_unique
    retry_log, = (work_dir / "fold").glob("prediction_*/retry_outputs/job_*/units.json")
    assert json.loads(retry_log.read_text()) == [["first_pose", "5"]]
    assert len(list((work_dir / "fold").glob("prediction_*/outputs/job_*/units.json"))) == 2
    retried = result.df[result.df["poses"].str.contains("/retry_outputs/")]
    assert set(retried["poses_description"]) == {"first_pose_s5_0", "first_pose_s5_1"}
    assert (result.df["fold_affinity_pred_value"] == 2.0).all()
    assert all(Path(path).is_file() for path in result.df["fold_pae_location"])
    cached = runner.run(Poses(paths, work_dir=str(work_dir)), "fold")
    assert cached.poses_list() == result.poses_list()


def test_stock_mode_retry_preserves_seed_and_output_names(tmp_path, runner, monkeypatch):
    monkeypatch.setenv("KIT_TEST_CASE", "stock-retry")
    source = tmp_path / "first_pose.yaml"
    source.write_text("sequences: []")
    result = runner.run(
        Poses([str(source)], work_dir=str(tmp_path)),
        "fold", options="--mode off --seed 9",
    )
    row, = result.df.itertuples()
    assert row.poses_description == "first_pose_model_0"
    assert "/retry_outputs/" in row.poses
    assert Path(row.poses).read_text() == "first_pose 9 0"


@pytest.mark.parametrize(("case", "error"), [
    ("still-fails", "first_pose \\(seed 5\\)"),
    ("bad-options", "exited with code 2"),
    ("preflight", "exited with code 3"),
])
def test_failed_stage_does_not_publish_scores(tmp_path, runner, monkeypatch, case, error):
    monkeypatch.setenv("KIT_TEST_CASE", case)
    source = tmp_path / "first_pose.yaml"
    source.write_text("sequences: []")
    with pytest.raises(runner.CrashError, match=error):
        runner.run(
            Poses([str(source)], work_dir=str(tmp_path)), "fold", options="--seeds 2,5 --diffusion_samples 2"
        )
    stage = tmp_path / "fold"
    assert not list(stage.glob("Boltz2Anthropic_scores.*"))
    assert len(list(stage.glob("prediction_*/retry_outputs/job_*/units.json"))) == (1 if case == "still-fails" else 0)
