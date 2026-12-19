"""CPU contract tests for the five model-specific LocalFold runners."""
import json
from pathlib import Path
import sys

import pytest

from protflow import require_config
from protflow.jobstarters import LocalJobStarter
from protflow.poses import Poses
from protflow.runners import Runner
from protflow.tools import (
    Boltz2Cuda, BoltzParams, Chai1Cuda, ColabfoldCuda, LocalFoldParams, Mol1, ProtenixV2Cuda,
)


# Exercise real shell quoting, batch files, and the duplicate best-model output.
FAKE_BINARY = r'''
import json, shlex, sys
from pathlib import Path

opts = dict(arg[2:].partition("=")[::2] for arg in sys.argv[1:])
if "fail" in opts:
    sys.exit("fake worker failure")
if "batch" in opts:
    lines = [shlex.split(s) for s in Path(opts["batch"]).read_text().splitlines()]
else:
    lines = [[opts["out"], "--job=" + opts["job"]]]
for output, job in lines:
    data = json.loads(Path(job.removeprefix("--job=")).read_text())
    out = Path(output)
    seeds = opts.get("seeds", opts.get("seed", "0")).split(",")
    samples = int(opts.get("samples", 1))
    records = ["seed,sample,ranking_score"]
    def write(path):
        path.write_text(json.dumps(opts))
        summary = {"mean_plddt": 85, "ptm": 0.6, "iptm": None}
        if opts["model"].endswith("multimer_v3"):
            summary["iptm"] = 0.8
        if not opts["model"].startswith("model_"):
            summary["ranking_score"] = 0.5
        path.with_name(path.stem + "_summary_confidences.json").write_text(json.dumps(summary))
        if "missing" not in opts:
            path.with_name(path.stem + "_confidences.json").write_text(
                "{" if "corrupt" in opts else json.dumps({"atom_plddts": [85], "pae": [[0]]}))
    write(out)
    if "relax" in opts:
        out.with_name(out.stem + "_relaxed.pdb").write_text("relaxed")
    if len(seeds) * samples > 1:
        for seed in seeds:
            for i in range(samples):
                tag = ("_seed" + seed if len(seeds) > 1 else "") + "_sample" + str(i)
                write(out.with_stem(out.stem + tag))
                records.append(f"{seed},{i},{0.5+i*0.0001}")
        if "partial" in opts:
            records.pop()
        if "duplicate" in opts:
            records.append(records[-1])
        out.with_name(out.stem + "_ranking_scores.csv").write_text("\n".join(records))
'''


@pytest.fixture
def binaries(tmp_path, monkeypatch):
    folder = tmp_path / "cuda bin"
    folder.mkdir()
    for name in ("cf-af2", "cf-af3"):
        path = folder / name
        path.write_text(f"#!{sys.executable}\n" + FAKE_BINARY)
        path.chmod(0o755)
    cfg = require_config()
    monkeypatch.setattr(cfg, "LOCALFOLD_DIR", str(folder), raising=False)
    monkeypatch.setattr(cfg, "LOCALFOLD_PRE_CMD", "", raising=False)
    monkeypatch.setattr(cfg, "LOCALFOLD_WEIGHTS_DIR", "", raising=False)
    return folder


def inputs(tmp_path, names=("first_pose",), sequence="MAE"):
    paths = []
    for name in names:
        path = tmp_path / f"{name}.fa"
        path.write_text(f">{name}\n{sequence}\n")
        paths.append(str(path))
    return Poses(paths, work_dir=str(tmp_path / "work dir"), jobstarter=LocalJobStarter(max_cores=2))


@pytest.mark.parametrize("runner,model", [
    (Mol1, "mol1"), (Boltz2Cuda, "boltz2"), (Chai1Cuda, "chai1"),
    (ProtenixV2Cuda, "protenix2"), (ColabfoldCuda, "model_1_ptm"),
])
def test_default_model_and_cache(tmp_path, binaries, runner, model):
    predictor = runner(weights_dir=tmp_path / "weight files")
    poses = predictor.run(inputs(tmp_path), "fold", collect_confidences=True)
    row = poses.df.iloc[0]
    assert row.fold_model == model
    assert row.fold_pae == [[0]]
    assert row.poses_description == Path(row.poses).stem == "first_pose_0001"
    assert Path(row.poses).suffix == (".pdb" if runner is ColabfoldCuda else ".cif")
    opts = json.loads(Path(row.poses).read_text())
    assert opts["model"] == model and "search" not in opts
    assert opts["weights-dir"] == str(tmp_path / "weight files")
    cached = predictor.run(inputs(tmp_path), "fold", options="--fail")
    assert cached.df.iloc[0].poses == row.poses


def test_batch_and_rank_every_seed(tmp_path, binaries):
    names = ("case_a", "case_a_sample1")
    runner = Boltz2Cuda(jobstarter=LocalJobStarter(max_cores=1))
    poses = runner.run(inputs(tmp_path, names), "ensemble", seeds=[4, 6], options="--samples=2")
    assert len(poses) == 8
    for name, group in poses.df.groupby("ensemble_input_description"):
        assert group.poses_description.tolist() == [f"{name}_{i:04d}" for i in range(1, 5)]
        assert group.ensemble_sample.tolist() == [1, 1, 0, 0]
        assert group.ensemble_seed.tolist() == [4, 6, 4, 6]
    assert len(list(tmp_path.rglob("batch_0001.txt"))) == 1
    old = poses.df.poses.tolist()
    poses = runner.run(inputs(tmp_path, names), "ensemble", seeds=[4, 6], options="--samples=2",
                       return_top_n_models=1, batch=False, overwrite=True)
    assert poses.df.ensemble_sample.tolist() == [1] * 4
    assert not set(old).intersection(poses.df.poses)
    assert all(Path(path).exists() for path in old)


def test_mol1_boltz_params_and_overrides(tmp_path, binaries):
    poses = inputs(tmp_path, ("one", "two"))
    poses.df["extra"] = ["GAG", "TTT"]
    poses.df["flags"] = ["--recycles 2", "--recycles=4"]
    params = BoltzParams()
    params.add_protein(sequence="extra", id=["B", "C"], poses_cols=["sequence"])
    result = Mol1(bin_path=binaries / "cf-af3").run(
        poses, "mol", options="--recycles=1", pose_options="flags", params=params)
    for i, row in result.df.iterrows():
        job = json.loads(Path(row.mol_input_json).read_text())
        chain = job["sequences"][1]["protein"]
        assert chain["id"] == ["B", "C"] and chain["sequence"] == row.extra
        assert json.loads(Path(row.poses).read_text())["recycles"] == str(2 + 2*i)


def test_boltz_yaml_relative_msa(tmp_path, binaries):
    source = tmp_path / "job.yaml"
    source.write_text("sequences:\n  - protein: {id: A, sequence: MAE, msa: query.a3m}\n")
    (tmp_path / "query.a3m").write_text(">q\nMAE\n")
    poses = Poses([str(source)], work_dir=str(tmp_path), jobstarter=LocalJobStarter())
    params = BoltzParams()
    params.add_ligand("ATP", id="B", ligand_type="ccd")
    row = Boltz2Cuda().run(poses, "boltz", params=params).df.iloc[0]
    first, second = json.loads(Path(row.boltz_input_json).read_text())["sequences"]
    assert first["protein"]["unpairedMsa"] == ">q\nMAE\n"
    assert second == {"ligand": {"id": "B", "ccdCodes": ["ATP"]}}


def test_protenix_native_job(tmp_path, binaries):
    pose = inputs(tmp_path)
    (tmp_path / "msa.a3m").write_text(">query\nMAE\n")
    source = tmp_path / "native.json"
    job = {"sequences": [{"proteinChain": {"sequence": "MAE", "count": 2}},
                         {"ligand": {"ligand": "CCD_ATP", "count": 1}}],
           "unpairedMsaPath": "msa.a3m", "modelSeeds": [9]}
    source.write_text(json.dumps([job]))
    pose.df["source"] = [str(source)]
    row = ProtenixV2Cuda().run(pose, "pred", json_column="source").df.iloc[0]
    first, second = json.loads(Path(row.pred_input_json).read_text())["sequences"]
    assert first["protein"]["id"] == ["A", "B"]
    assert first["protein"]["unpairedMsa"] == ">query\nMAE\n"
    assert second["ligand"]["id"] == "C" and row.pred_seed == 9


def test_af2_models_seeds_and_relax(tmp_path, binaries):
    result = ColabfoldCuda().run(inputs(tmp_path, sequence="MAE:ABC"), "af", seeds=[1, 2],
                                 models=["model_2_multimer_v3", "model_1_multimer_v3"],
                                 return_top_n_poses=None, options="--relax")
    assert len(result) == 4
    assert result.df.af_seed.tolist() == [1, 2, 1, 2]
    assert result.df.af_ranking_score.tolist() == pytest.approx([0.76] * 4)
    assert all(Path(path).exists() for path in result.df.af_relaxed_location)


def test_af2_a3m(tmp_path, binaries):
    path = tmp_path / "query.a3m"
    path.write_text(">q\nMAE\n>hit\nM-E\n")
    poses = Poses([str(path)], work_dir=str(tmp_path), jobstarter=LocalJobStarter())
    row = ColabfoldCuda().run(poses, "af").df.iloc[0]
    assert Path(json.loads(Path(row.poses).read_text())["a3m"]).read_text() == path.read_text()
    assert row.af_ranking_score == 0.85


@pytest.mark.parametrize("flag,match", [
    ("--missing", "confidences.json"), ("--corrupt", "JSONDecodeError"), ("--fail", "fake worker"),
    ("--samples=2 --partial", "Missing seed/sample"), ("--samples=2 --duplicate", "Duplicate"),
])
def test_failed_job_does_not_publish(tmp_path, binaries, flag, match):
    poses = inputs(tmp_path)
    original = poses.df.copy()
    with pytest.raises(Runner.CrashError, match=match):
        Chai1Cuda().run(poses, "bad", options=flag)
    assert poses.df.equals(original)
    assert not list(tmp_path.rglob("Chai1Cuda_scores.*"))


def test_validation_before_dispatch(tmp_path, binaries):
    poses = inputs(tmp_path)
    with pytest.raises(ValueError, match="--gpus"):
        Chai1Cuda().run(poses, "bad", options="--gpus=2")
    with pytest.raises(ValueError, match="--model"):
        Mol1().run(poses, "bad", pose_options=["--model=af3"])
    with pytest.raises(ValueError, match="only once"):
        Mol1().run(poses, "bad", seeds=[1], options="--seed 3")
    with pytest.raises(ValueError, match="distinct"):
        Mol1().run(poses, "bad", seeds=[1, 1])
    with pytest.raises(ValueError, match="AF2 models"):
        ColabfoldCuda().run(poses, "bad", models=["af3"])
    params = LocalFoldParams()
    params.add_ligand("ATP", id="B", ligand_type="ccd")
    with pytest.raises(ValueError, match="protein chains only"):
        ColabfoldCuda().run(poses, "bad", params=params)
    poses.df["job"] = [{"sequences": [{"proteinChain": {"sequence": "MAE"}}], "constraint": {}}]
    with pytest.raises(ValueError, match="constraint"):
        ProtenixV2Cuda().run(poses, "bad", json_column="job")
    with pytest.raises(FileNotFoundError):
        Mol1(bin_path=tmp_path / "absent")
    assert not list(tmp_path.rglob("*cmds.txt"))


def test_boltz_properties_and_mol1_contacts_are_not_dropped(tmp_path, binaries):
    source = tmp_path / "input.yaml"
    source.write_text("sequences:\n  - protein: {id: A, sequence: MAE}\nproperties: []\n")
    poses = Poses([str(source)], work_dir=str(tmp_path))
    with pytest.raises(ValueError, match="properties"):
        Boltz2Cuda().run(poses, "bad")
    source.write_text("sequences:\n  - protein: {id: A, sequence: MAE}\n"
                      "constraints:\n  - contact: {token1: [A, 1], token2: [A, 2]}\n")
    with pytest.raises(ValueError, match="constraints"):
        Mol1().run(poses, "bad")
    assert not list(tmp_path.rglob("*cmds*"))


def test_af2_automatic_multimer_and_inline_msa(tmp_path, binaries):
    poses = inputs(tmp_path)
    poses.df["job"] = [{"sequences": [{"protein": {
        "id": ["A", "B"], "sequence": "MAE", "unpairedMsa": ">q\nMAE\n",
    }}], "modelSeeds": [8]}]
    row = ColabfoldCuda().run(poses, "af", json_column="job").df.iloc[0]
    assert row.af_model == "model_1_multimer_v3" and row.af_seed == 8
    paths = json.loads(Path(row.poses).read_text())["a3m"].split(",")
    assert len(paths) == 2 and all(Path(p).read_text() == ">q\nMAE\n" for p in paths)
    assert "unpairedMsa" in row.job["sequences"][0]["protein"]


def test_af3_json_seeds_and_pdb(tmp_path, binaries):
    job = tmp_path / "input.json"
    job.write_text(json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "MAE"}}],
                               "modelSeeds": [5, 9], "dialect": "alphafold3", "version": 4}))
    poses = Poses([str(job)], work_dir=str(tmp_path), jobstarter=LocalJobStarter())
    result = Mol1().run(poses, "mol", output_format="pdb")
    assert result.df.mol_seed.tolist() == [5, 9]
    assert all(Path(path).suffix == ".pdb" for path in result.df.poses)
