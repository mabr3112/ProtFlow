"""CPU checks for model-specific behavior beyond the shared LocalFold tests."""
import json
from pathlib import Path
import shlex
import sys

import pytest

from protflow import require_config
from protflow.jobstarters import LocalJobStarter
from protflow.poses import Poses
from protflow.runners import Runner
from protflow.tools import Boltz2Cuda, BoltzParams, Chai1Cuda, ColabfoldCuda, Mol1, ProtenixV2Cuda


def write_fold(out, opts):
    """Save argv in place of coordinates so tests can inspect the dispatched flags."""
    out.write_text(json.dumps(opts))
    summary = {"mean_plddt": 85, "ptm": 0.6, "ranking_score": 0.5}
    if opts["model"].endswith("_multimer_v3"):
        summary["iptm"] = 0.8
    out.with_name(out.stem + "_summary_confidences.json").write_text(json.dumps(summary))
    if "missing" not in opts:
        out.with_name(out.stem + "_confidences.json").write_text('{"atom_plddts":[85],"pae":[[0]]}')


def fake_start(self, cmds, **kwargs):
    """Emulate cf-af2 and cf-af3 at the jobstarter boundary, without spawning workers."""
    for cmd in cmds:
        binary, *args = shlex.split(cmd)
        opts = dict(arg[2:].partition("=")[::2] for arg in args)
        assert Path(binary).name == ("cf-af2" if opts["model"].startswith("model_") else "cf-af3")
        if "batch" in opts:
            jobs = [shlex.split(line) for line in Path(opts["batch"]).read_text().splitlines()]
        else:
            jobs = [(opts["out"], opts["job"])]
        seeds = opts.get("seeds", opts.get("seed", "0")).split(",")
        samples = int(opts.get("samples", 1))
        for output, job in jobs:
            assert Path(job.removeprefix("--job=")).is_file()
            out = Path(output)
            write_fold(out, opts)  # The binary also writes a copy of the best sample.
            if "relax" in opts:
                out.with_stem(out.stem + "_relaxed").write_text("relaxed")
            if len(seeds) * samples > 1:
                records = ["seed,sample,ranking_score"]
                for seed in seeds:
                    tag = f"_seed{seed}" if len(seeds) > 1 else ""
                    for i in range(samples):
                        write_fold(out.with_stem(f"{out.stem}{tag}_sample{i}"), opts)
                        records.append(f"{seed},{i},{0.5 + i * 0.0001}")
                if "partial" in opts:
                    records.pop()
                out.with_name(out.stem + "_ranking_scores.csv").write_text("\n".join(records))


@pytest.fixture(autouse=True)
def binaries(tmp_path, monkeypatch):
    folder = tmp_path / "cuda bin"
    folder.mkdir()
    for name in ("cf-af2", "cf-af3"):
        (folder / name).symlink_to(sys.executable)
    cfg = require_config()
    monkeypatch.setattr(cfg, "LOCALFOLD_DIR", str(folder), raising=False)
    monkeypatch.setattr(cfg, "LOCALFOLD_PRE_CMD", "", raising=False)
    monkeypatch.setattr(cfg, "LOCALFOLD_WEIGHTS_DIR", "", raising=False)
    monkeypatch.setattr(LocalJobStarter, "start", fake_start)


def inputs(tmp_path, names=("first_pose",)):
    paths = []
    for name in names:
        path = tmp_path / f"{name}.fa"
        path.write_text(f">{name}\nMAE\n")
        paths.append(str(path))
    return Poses(paths, work_dir=str(tmp_path / "work dir"), jobstarter=LocalJobStarter())


def test_chai_confidences_and_cache(tmp_path):
    runner = Chai1Cuda(weights_dir=tmp_path / "weight files")
    row = runner.run(inputs(tmp_path), "fold", collect_confidences=True).df.iloc[0]
    opts = json.loads(Path(row.poses).read_text())
    assert opts["model"] == "chai1" and "search" not in opts
    assert opts["weights-dir"] == str(tmp_path / "weight files")
    assert row.fold_pae == [[0]]
    assert runner.run(inputs(tmp_path), "fold").df.iloc[0].poses == row.poses


def test_boltz_batch_and_rank_per_seed(tmp_path):
    names = ("case_a", "case_a_sample1")
    runner = Boltz2Cuda()
    settings = dict(seeds=[4, 6], options="--samples=2")
    poses = runner.run(inputs(tmp_path, names), "fold", **settings)
    assert len(poses) == 8
    assert len(list(tmp_path.rglob("batch_0001.txt"))) == 1
    for name, group in poses.df.groupby("fold_input_description"):
        assert group.poses_description.tolist() == [f"{name}_{i:04d}" for i in range(1, 5)]
        assert group.fold_sample.tolist() == [1, 1, 0, 0]
        assert group.fold_seed.tolist() == [4, 6, 4, 6]
    top = runner.run(inputs(tmp_path, names), "fold", **settings, return_top_n_models=1, overwrite=True)
    assert top.df.fold_sample.tolist() == [1] * 4
    assert set(poses.df.poses).isdisjoint(top.df.poses)


def test_mol1_boltz_params_and_overrides(tmp_path):
    poses = inputs(tmp_path, ("one", "two"))
    poses.df["extra"] = ["GAG", "TTT"]
    poses.df["flags"] = ["--recycles 2", "--recycles=4"]
    params = BoltzParams()
    params.add_protein(sequence="extra", id=["B", "C"], poses_cols=["sequence"])
    result = Mol1().run(poses, "mol", options="--recycles=1", pose_options="flags", params=params)
    for row, expected in zip(result.df.itertuples(), ["2", "4"], strict=True):
        chain = json.loads(Path(row.mol_input_json).read_text())["sequences"][1]["protein"]
        assert chain["id"] == ["B", "C"] and chain["sequence"] == row.extra
        opts = json.loads(Path(row.poses).read_text())
        assert opts["model"] == "mol1" and opts["recycles"] == expected


def test_boltz_yaml_relative_msa(tmp_path):
    source = tmp_path / "job.yaml"
    source.write_text("sequences:\n  - protein: {id: A, sequence: MAE, msa: query.a3m}\n")
    (tmp_path / "query.a3m").write_text(">q\nMAE\n")
    poses = Poses([str(source)], work_dir=str(tmp_path), jobstarter=LocalJobStarter())
    params = BoltzParams()
    params.add_ligand("ATP", id="B", ligand_type="ccd")
    row = Boltz2Cuda().run(poses, "boltz", params=params).df.iloc[0]
    first, second = json.loads(Path(row.boltz_input_json).read_text())["sequences"]
    assert row.boltz_model == "boltz2"
    assert first["protein"]["unpairedMsa"] == ">q\nMAE\n"
    assert second == {"ligand": {"id": "B", "ccdCodes": ["ATP"]}}


def test_protenix_native_job(tmp_path):
    poses = inputs(tmp_path)
    (tmp_path / "msa.a3m").write_text(">query\nMAE\n")
    source = tmp_path / "native.json"
    job = {"sequences": [{"proteinChain": {"sequence": "MAE", "count": 2}},
                         {"ligand": {"ligand": "CCD_ATP", "count": 1}}],
           "unpairedMsaPath": "msa.a3m", "modelSeeds": [9]}
    source.write_text(json.dumps([job]))
    poses.df["source"] = [str(source)]
    row = ProtenixV2Cuda().run(poses, "pred", json_column="source").df.iloc[0]
    first, second = json.loads(Path(row.pred_input_json).read_text())["sequences"]
    assert row.pred_model == "protenix2" and row.pred_seed == 9
    assert first["protein"]["id"] == ["A", "B"] and second["ligand"]["id"] == "C"
    assert first["protein"]["unpairedMsa"] == ">query\nMAE\n"


def test_af2_a3m_checkpoint_ensemble(tmp_path):
    path = tmp_path / "query.a3m"
    path.write_text(">q\nMAE\n>hit\nM-E\n")
    poses = Poses([str(path)], work_dir=str(tmp_path), jobstarter=LocalJobStarter())
    result = ColabfoldCuda().run(poses, "af", seeds=[1, 2], models=["model_1_ptm", "model_2_ptm"],
                                return_top_n_poses=None, options="--relax")
    assert result.df.af_seed.tolist() == [1, 2, 1, 2]
    assert result.df.af_ranking_score.tolist() == [0.85] * 4
    assert all(Path(p).exists() for p in result.df.af_relaxed_location)
    opts = json.loads(Path(result.df.iloc[0].poses).read_text())
    assert Path(opts["a3m"]).read_text() == path.read_text()


def test_af2_automatic_multimer_and_inline_msa(tmp_path):
    poses = inputs(tmp_path)
    poses.df["job"] = [{"sequences": [{"protein": {
        "id": ["A", "B"], "sequence": "MAE", "unpairedMsa": ">q\nMAE\n",
    }}]}]
    row = ColabfoldCuda().run(poses, "af", json_column="job").df.iloc[0]
    assert row.af_model == "model_1_multimer_v3" and row.af_ranking_score == pytest.approx(0.76)
    paths = json.loads(Path(row.poses).read_text())["a3m"].split(",")
    assert len(paths) == 2 and all(Path(p).read_text() == ">q\nMAE\n" for p in paths)


@pytest.mark.parametrize("flag,match", [("--missing", "confidences.json"), ("--partial", "Missing seed/sample")])
def test_incomplete_job_does_not_publish(tmp_path, flag, match):
    poses = inputs(tmp_path)
    original = poses.df.copy()
    with pytest.raises(Runner.CrashError, match=match):
        Chai1Cuda().run(poses, "bad", seeds=[1, 2], options=f"--samples=2 {flag}")
    assert poses.df.equals(original)
    assert not list(tmp_path.rglob("Chai1Cuda_scores.*"))


def test_validation_before_dispatch(tmp_path):
    poses = inputs(tmp_path)
    with pytest.raises(ValueError, match="--gpus"):
        Chai1Cuda().run(poses, "bad", options="--gpus=2")
    with pytest.raises(ValueError, match="--model"):
        Mol1().run(poses, "bad", pose_options=["--model=af3"])
    with pytest.raises(ValueError, match="only once"):
        Mol1().run(poses, "bad", seeds=[1], options="--seed 3")
