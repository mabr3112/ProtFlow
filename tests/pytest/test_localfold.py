"""CPU regressions for the LocalFold (colabfold-cuda) runner: inputs, commands, collection."""

import json
import os
import shlex
from pathlib import Path

import pytest

from protflow.jobstarters import JobStarter
from protflow.poses import Poses
from protflow.tools.localfold import (
    LocalFold,
    LocalFoldParams,
    collect_localfold_scores,
    convert_poses_to_localfold_json,
    check_pose_name_collisions,
)

SEQ = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGY"


############################################ helpers ############################################

def _binaries(tmp_path) -> str:
    """A checkout with the three binaries built."""
    checkout = tmp_path / "colabfold-cuda"
    checkout.mkdir(exist_ok=True)
    for binary in ("cf-af3", "cf-af2", "cf-ef2"):
        path = checkout / binary
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)
    return str(checkout)


def _runner(tmp_path, pre_cmd: str = "", weights_dir: str = None) -> LocalFold:
    runner = LocalFold.__new__(LocalFold)
    runner.localfold_dir = _binaries(tmp_path)
    runner.pre_cmd = pre_cmd
    runner.weights_dir = weights_dir
    runner.name = "LocalFold"
    runner.index_layers = 1
    runner.jobstarter = None
    return runner


def _job_poses(tmp_path, names=("first", "second"), **extra) -> Poses:
    paths = []
    for name in names:
        path = tmp_path / f"{name}.json"
        job = {
            "name": name,
            "sequences": [{"protein": {"id": "A", "sequence": SEQ}}],
            "dialect": "alphafold3",
            "version": 4,
            **extra,
        }
        path.write_text(json.dumps(job))
        paths.append(str(path))
    return Poses(poses=paths, work_dir=str(tmp_path / "runs"))


def _write_fold_outputs(out_path: str, samples: int = 0, ranking: float = 0.5, relaxed: bool = False) -> None:
    """Write what a cf-* binary writes for one fold: structure plus the two confidence files."""
    out = Path(out_path)
    stems = [out.stem] if not samples else [f"{out.stem}_sample{i}" for i in range(samples)]
    for i, stem in enumerate(stems):
        (out.parent / f"{stem}{out.suffix}").write_text("ATOM\n")
        (out.parent / f"{stem}_confidences.json").write_text(json.dumps({"pae": [[0.0]], "atom_plddts": [90.0]}))
        (out.parent / f"{stem}_summary_confidences.json").write_text(json.dumps({
            "ptm": 0.8, "iptm": 0.7, "mean_plddt": 88.0 + i, "has_clash": 0.0,
            "fraction_disordered": 0.1, "ranking_score": ranking + i,
        }))
    if samples:  # the binary also writes the best sample at the plain stem
        (out.parent / f"{out.stem}{out.suffix}").write_text("ATOM\n")
        (out.parent / f"{out.stem}_confidences.json").write_text(json.dumps({"pae": [[0.0]]}))
        (out.parent / f"{out.stem}_summary_confidences.json").write_text(json.dumps({
            "ptm": 0.8, "iptm": 0.7, "mean_plddt": 88.0, "ranking_score": ranking + samples - 1,
        }))
    if relaxed:
        (out.parent / f"{out.stem}_relaxed{out.suffix}").write_text("ATOM\n")


def _declare_inputs(out_dir, names, output_format: str = "pdb") -> None:
    """Write the batch file the runner leaves beside output/, naming the submitted poses."""
    batch_dir = Path(out_dir).parent / "batch_files"
    batch_dir.mkdir(exist_ok=True)
    (batch_dir / "batch_0001.txt").write_text("".join(
        f"{shlex.quote(str(Path(out_dir) / f'{name}.{output_format}'))} --job=/inputs/{name}.json\n"
        for name in names
    ))


class _FakeJobStarter(JobStarter):
    """Records the commands and writes the outputs the binaries would have written."""
    def __init__(self, max_cores: int = 2, samples: int = 0):
        super().__init__(max_cores=max_cores)
        self.cmds = None
        self.samples = samples

    def start(self, cmds: list, jobname: str, wait: bool = True, output_path: str = None) -> None:
        self.cmds = cmds
        for cmd in cmds:
            tokens = shlex.split(cmd)
            batch = [token.removeprefix("--batch=") for token in tokens if token.startswith("--batch=")]
            if batch:
                for line in Path(batch[0]).read_text().splitlines():
                    _write_fold_outputs(shlex.split(line)[0], samples=self.samples)
            for token in tokens:
                if token.startswith("--out="):
                    _write_fold_outputs(token.removeprefix("--out="), samples=self.samples)

    def wait_for_job(self, jobname: str, interval: int = 5) -> None:
        return None


############################################ model -> binary ############################################

@pytest.mark.parametrize("model,binary", [
    ("af3", "cf-af3"), ("boltz2", "cf-af3"), ("chai1", "cf-af3"), ("helico", "cf-af3"),
    ("model_1_ptm", "cf-af2"), ("model_5_multimer_v3", "cf-af2"),
    ("ef2", "cf-ef2"), ("ef2-fast-600m", "cf-ef2"), ("ef2.1-fast", "cf-ef2"),
])
def test_model_selects_its_binary(tmp_path, model, binary):
    assert Path(_runner(tmp_path).resolve_binary(model)).name == binary


def test_unknown_model_is_refused(tmp_path):
    with pytest.raises(KeyError, match="Unknown LocalFold model"):
        _runner(tmp_path).resolve_binary("alphafold9")


def test_unbuilt_binary_is_reported(tmp_path):
    runner = _runner(tmp_path)
    os.remove(os.path.join(runner.localfold_dir, "cf-ef2"))
    with pytest.raises(FileNotFoundError, match="build.sh ef2"):
        runner.resolve_binary("ef2")


############################################ options and commands ############################################

@pytest.mark.parametrize("options", ["--out=mine.pdb", "--job=mine.json", "--model=boltz2", "--batch=lines.txt"])
def test_runner_owned_options_are_refused(tmp_path, options):
    with pytest.raises(KeyError, match="sets these options itself"):
        _runner(tmp_path)._parse_options("af3", options, None, False, False)


def test_options_carry_model_weights_and_search(tmp_path):
    runner = _runner(tmp_path, weights_dir="/shared/weights")
    parsed = runner._parse_options("boltz2", "--samples=5 --recycles=3", None, False, True)
    assert "--model=boltz2" in parsed and "--weights-dir=/shared/weights" in parsed
    assert "--samples=5" in parsed and "--recycles=3" in parsed and "--search" in parsed
    assert "--accept-model-terms" not in parsed


def test_accept_model_terms_is_opt_in(tmp_path):
    assert "--accept-model-terms=alphafold3" in _runner(tmp_path)._parse_options("af3", "", None, True, False)


def test_batch_lines_and_command(tmp_path):
    runner = _runner(tmp_path, pre_cmd="source /env/bin/activate")
    jobs = [(str(tmp_path / f"out_{i}.pdb"), str(tmp_path / f"in_{i}.json")) for i in range(4)]
    batch_files = runner._write_batch_files(jobs, str(tmp_path / "batches"), max_cores=2)
    assert len(batch_files) == 2
    lines = Path(batch_files[0]).read_text().splitlines()
    assert shlex.split(lines[0]) == [jobs[0][0], f"--job={jobs[0][1]}"]

    cmds = runner._write_cmds(runner.resolve_binary("ef2"), jobs, ["--model=ef2"] * 2, batch_files)
    assert cmds[0].startswith("source /env/bin/activate; ")  # prepend_cmd, not a bare space
    assert f"--batch={batch_files[0]}" in cmds[0] and "cf-ef2" in cmds[0]


def test_single_fold_commands(tmp_path):
    runner = _runner(tmp_path)
    jobs = [("/out/first.cif", "/in/first.json")]
    cmd = runner._write_cmds(runner.resolve_binary("model_1_ptm"), jobs, ["--model=model_1_ptm"])[0]
    assert "--job=/in/first.json" in cmd and "--out=/out/first.cif" in cmd and "--batch" not in cmd


############################################ job checks ############################################

def test_af2_refuses_non_protein_jobs(tmp_path):
    poses = _job_poses(tmp_path, names=("ligand_job",))
    job = json.loads(Path(poses.poses_list()[0]).read_text())
    job["sequences"].append({"ligand": {"id": "L", "smiles": "CCO"}})
    Path(poses.poses_list()[0]).write_text(json.dumps(job))
    with pytest.raises(ValueError, match="protein chains only"):
        LocalFold.check_jobs_for_model(poses.poses_list(), "model_1_ptm")
    LocalFold.check_jobs_for_model(poses.poses_list(), "boltz2")  # af3 lineage takes it


def test_constraints_only_for_boltz2_and_chai1(tmp_path):
    poses = _job_poses(tmp_path, names=("constrained",), constraints=[{"contact": {"token1": ["A", 1], "token2": ["A", 9]}}])
    with pytest.raises(ValueError, match="only boltz2 and chai1 read"):
        LocalFold.check_jobs_for_model(poses.poses_list(), "af3")
    LocalFold.check_jobs_for_model(poses.poses_list(), "chai1")


def test_single_sequence_models_refuse_alignments(tmp_path):
    poses = _job_poses(tmp_path, names=("with_msa",))
    job = json.loads(Path(poses.poses_list()[0]).read_text())
    job["sequences"][0]["protein"]["unpairedMsa"] = ">q\\nSEQ\\n"
    Path(poses.poses_list()[0]).write_text(json.dumps(job))
    for model in ("ef2-fast-600m", "helico"):
        with pytest.raises(ValueError, match="no alignment and no template"):
            LocalFold.check_jobs_for_model(poses.poses_list(), model)
    LocalFold.check_jobs_for_model(poses.poses_list(), "ef2")  # the released checkpoint reads one


############################################ input preparation ############################################

def test_fasta_poses_become_af3_jobs(tmp_path):
    fasta = tmp_path / "binder.fasta"
    fasta.write_text(f">binder\n{SEQ}:{SEQ}\n")
    poses = Poses(poses=[str(fasta)], work_dir=str(tmp_path / "runs"))
    convert_poses_to_localfold_json(poses, prefix="jobs", seeds=[1, 2])
    job = json.loads(Path(poses.poses_list()[0]).read_text())
    assert job["dialect"] == "alphafold3" and job["version"] in (1, 2, 3, 4)
    assert [entry["protein"]["id"] for entry in job["sequences"]] == ["A", "B"]
    assert job["sequences"][0]["protein"]["sequence"] == SEQ
    assert job["modelSeeds"] == [1, 2]


def test_inline_alignment_is_read_from_file(tmp_path):
    a3m = tmp_path / "query.a3m"
    a3m.write_text(f">q\n{SEQ}\n")
    fasta = tmp_path / "pose.fasta"
    fasta.write_text(f">pose\n{SEQ}\n")
    poses = Poses(poses=[str(fasta)], work_dir=str(tmp_path / "runs"))
    convert_poses_to_localfold_json(poses, prefix="jobs", msa=str(a3m))
    protein = json.loads(Path(poses.poses_list()[0]).read_text())["sequences"][0]["protein"]
    assert protein["unpairedMsa"].startswith(">q") and protein["pairedMsa"] == ""


def test_params_add_entities_constraints_and_bonds(tmp_path):
    poses = _job_poses(tmp_path, names=("complex",))
    poses.df["ligand_smiles"] = ["CC(=O)O"]
    params = LocalFoldParams()
    params.add_protein(sequence=SEQ, id="T", modifications=[{"ccd": "SEP", "position": 3}])
    params.add_dna(sequence="ACGT", id="D", modifications=[{"modificationType": "6MA", "basePosition": 2}])
    params.add_rna(sequence="ACGU", id="R")
    params.add_ligand(ligand="ligand_smiles", id="L", poses_cols=["ligand"])
    params.add_ligand(ligand="NAG,NAG,BMA", id="G", ligand_type="ccd")
    params.add_constraint("contact", token1=["A", 10], token2=["T", 44], max_distance=8.0)
    params.add_bonded_atom_pair(["A", 12, "SG"], ["L", 1, "C25"])
    params.generate_json_files(poses, str(tmp_path / "inputs"))

    job = json.loads(Path(poses.poses_list()[0]).read_text())
    kinds = [key for entry in job["sequences"] for key in entry]
    assert kinds == ["protein", "protein", "dna", "rna", "ligand", "ligand"]
    assert job["sequences"][1]["protein"]["modifications"] == [{"ptmType": "SEP", "ptmPosition": 3}]
    assert job["sequences"][2]["dna"]["modifications"] == [{"modificationType": "6MA", "basePosition": 2}]
    assert job["sequences"][4]["ligand"]["smiles"] == "CC(=O)O"
    assert job["sequences"][5]["ligand"]["ccdCodes"] == ["NAG", "NAG", "BMA"]
    assert job["constraints"] == [{"contact": {"token1": ["A", 10], "token2": ["T", 44], "max_distance": 8.0}}]
    assert job["bondedAtomPairs"] == [[["A", 12, "SG"], ["L", 1, "C25"]]]


def test_params_template_is_inlined_on_the_named_chain(tmp_path):
    mmcif = tmp_path / "template.cif"
    mmcif.write_text("data_template\n#\n")
    poses = _job_poses(tmp_path, names=("templated",))
    params = LocalFoldParams()
    params.add_template(template=str(mmcif), chain_id="A", query_indices=[0, 1], template_indices=[0, 1])
    params.generate_json_files(poses, str(tmp_path / "inputs"))
    template = json.loads(Path(poses.poses_list()[0]).read_text())["sequences"][0]["protein"]["templates"][0]
    assert template["mmcif"].startswith("data_template") and template["queryIndices"] == [0, 1]


def test_params_msa_and_modifications_on_pose_chains(tmp_path):
    a3m = tmp_path / "pose.a3m"
    a3m.write_text(f">q\n{SEQ}\n")
    poses = _job_poses(tmp_path, names=("own_chains",))
    poses.df["msa_path"] = [str(a3m)]
    params = LocalFoldParams()
    params.add_poses_MSA(msa="msa_path", poses_cols=["msa"])
    params.add_poses_modification(position=5, ccd="PTR")
    params.generate_json_files(poses, str(tmp_path / "inputs"))
    protein = json.loads(Path(poses.poses_list()[0]).read_text())["sequences"][0]["protein"]
    assert protein["unpairedMsa"].startswith(">q")
    assert protein["modifications"] == [{"ptmType": "PTR", "ptmPosition": 5}]


def test_bad_modification_is_refused(tmp_path):
    with pytest.raises(KeyError, match="1-based position"):
        LocalFoldParams().add_protein(sequence=SEQ, id="A", modifications=[{"ccd": "SEP"}])


############################################ score collection ############################################

def test_collect_single_model_per_pose(tmp_path):
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    _write_fold_outputs(str(out_dir / "first.pdb"), relaxed=True)
    (out_dir / "first.a3m").write_text(">q\n")
    scores = collect_localfold_scores(str(out_dir))

    assert list(scores["description"]) == ["first_0001"]
    assert scores.loc[0, "location"].endswith("first_0001.pdb")
    assert os.path.isabs(scores.loc[0, "location"])                 # locations are absolute
    assert os.path.isabs(scores.loc[0, "summary_confidences_location"])
    assert os.path.realpath(scores.loc[0, "location"]) == str(out_dir / "first.pdb")
    assert scores.loc[0, "plddt"] == scores.loc[0, "mean_plddt"] == 88.0
    assert scores.loc[0, "ptm"] == 0.8 and scores.loc[0, "iptm"] == 0.7
    assert scores.loc[0, "relaxed_location"].endswith("first_relaxed.pdb")
    assert scores.loc[0, "msa_location"].endswith("first.a3m")
    assert "pae" not in scores.columns


def test_collect_ranks_samples_and_drops_the_duplicate(tmp_path):
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    _write_fold_outputs(str(out_dir / "first.pdb"), samples=3)
    scores = collect_localfold_scores(str(out_dir), collect_confidences=True)

    assert list(scores["description"]) == ["first_0001", "first_0002", "first_0003"]
    assert list(scores["ranking_score"]) == [2.5, 1.5, 0.5]          # best first
    assert list(scores["sample"]) == [2, 1, 0]
    assert os.path.realpath(scores.loc[0, "location"]) == str(out_dir / "first_sample2.pdb")
    assert set(scores["input_description"]) == {"first"}
    assert "pae" in scores.columns


def test_collect_is_idempotent(tmp_path):
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    _write_fold_outputs(str(out_dir / "first.pdb"), samples=2)
    first = collect_localfold_scores(str(out_dir))
    second = collect_localfold_scores(str(out_dir))
    assert list(first["description"]) == list(second["description"]) == ["first_0001", "first_0002"]


############################################ end to end ############################################

def test_run_batches_af3_and_returns_ranked_poses(tmp_path):
    poses = _job_poses(tmp_path)
    runner = _runner(tmp_path)
    jobstarter = _FakeJobStarter(max_cores=1, samples=2)
    poses = runner.run(poses=poses, prefix="fold", model="boltz2", options="--samples=2",
                       jobstarter=jobstarter, accept_model_terms=False)

    assert len(jobstarter.cmds) == 1 and "--batch=" in jobstarter.cmds[0]
    assert sorted(poses.df["poses_description"]) == ["first_0001", "first_0002", "second_0001", "second_0002"]
    assert poses.df["fold_ranking_score"].notna().all()
    assert os.path.isfile(os.path.join(str(tmp_path), "runs", "fold", f"LocalFold_scores.{poses.storage_format}"))


def test_run_without_batching_for_af2(tmp_path):
    poses = _job_poses(tmp_path)
    jobstarter = _FakeJobStarter(max_cores=2)
    poses = _runner(tmp_path).run(poses=poses, prefix="af2", model="model_1_ptm", jobstarter=jobstarter)
    assert len(jobstarter.cmds) == 2 and all("--batch=" not in cmd for cmd in jobstarter.cmds)
    assert sorted(poses.df["poses_description"]) == ["first_0001", "second_0001"]


def test_run_refuses_af3_without_accepted_terms(tmp_path):
    with pytest.raises(ValueError, match="accept_model_terms=True"):
        _runner(tmp_path).run(poses=_job_poses(tmp_path), prefix="terms", model="af3",
                              jobstarter=_FakeJobStarter())


def test_run_refuses_msa_server_for_esmfold2(tmp_path):
    with pytest.raises(ValueError, match="no alignment search"):
        _runner(tmp_path).run(poses=_job_poses(tmp_path), prefix="ef2_msa", model="ef2",
                              msa_setting="server", jobstarter=_FakeJobStarter())


def test_run_reuses_the_scorefile(tmp_path):
    poses = _job_poses(tmp_path)
    runner = _runner(tmp_path)
    first = _FakeJobStarter(max_cores=1)
    runner.run(poses=poses, prefix="cached", model="ef2", jobstarter=first)
    second = _FakeJobStarter(max_cores=1)
    runner.run(poses=_job_poses(tmp_path), prefix="cached", model="ef2", jobstarter=second)
    assert second.cmds is None


############################################ pose names are never parsed ############################################

class _StructureOnlyJobStarter(_FakeJobStarter):
    """A binary that wrote structures but no confidence files."""
    def start(self, cmds: list, jobname: str, wait: bool = True, output_path: str = None) -> None:
        self.cmds = cmds
        for cmd in cmds:
            for token in shlex.split(cmd):
                if token.startswith("--batch="):
                    for line in Path(token.removeprefix("--batch=")).read_text().splitlines():
                        Path(shlex.split(line)[0]).write_text("ATOM\n")


@pytest.mark.parametrize("names", [
    ("hAChE_0001_sample0", "hAChE_0001_sample1", "hAChE_0001_sample10"),   # an upstream sampling step
    ("design_0001", "design_0002", "hAChE_FRA_min_acyl_conf_0224_0001"),   # ProtFlow's own indexing
    ("x_relaxed", "y_confidences", "z_ranking_scores", "w.v2_sample"),     # names shaped like artifacts
    ("plain", "UPPER_CASE", "with.dots", "0001"),
])
def test_collect_reads_no_suffix_of_a_pose_name(tmp_path, names):
    """Whatever a pose is called, one fold per pose gives one row per pose."""
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    for name in names:
        _write_fold_outputs(str(out_dir / f"{name}.pdb"))
    _declare_inputs(out_dir, names)

    scores = collect_localfold_scores(str(out_dir))
    assert sorted(scores["input_description"]) == sorted(names)
    assert set(scores["description"]) == {f"{name}_0001" for name in names}
    assert scores["sample"].isna().all() and (scores["model_rank"] == 1).all()
    for name in names:
        row = scores[scores["input_description"] == name].iloc[0]
        assert os.path.realpath(row["location"]) == str(out_dir / f"{name}.pdb")


def test_collect_expands_samples_of_a_pose_whose_name_ends_in_sample(tmp_path):
    """cf-af3 --samples on a pose called design_sample3: the samples are still that pose's."""
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    _write_fold_outputs(str(out_dir / "design_sample3.pdb"), samples=2)
    _declare_inputs(out_dir, ["design_sample3"])

    scores = collect_localfold_scores(str(out_dir))
    assert list(scores["description"]) == ["design_sample3_0001", "design_sample3_0002"]
    assert set(scores["input_description"]) == {"design_sample3"}
    assert sorted(scores["sample"]) == [0, 1]


def test_collect_prefers_a_submitted_name_over_reading_it_as_a_sample(tmp_path):
    """design and design_sample0 submitted together: two poses, not one pose with a sample."""
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    for name in ("design", "design_sample0"):
        _write_fold_outputs(str(out_dir / f"{name}.pdb"))
    _declare_inputs(out_dir, ["design", "design_sample0"])

    scores = collect_localfold_scores(str(out_dir))
    assert sorted(scores["description"]) == ["design_0001", "design_sample0_0001"]
    assert scores["sample"].isna().all()
    assert os.path.realpath(scores[scores["input_description"] == "design"].iloc[0]["location"]) == str(out_dir / "design.pdb")


@pytest.mark.parametrize("inputs_known", [True, False])
def test_collect_groups_samples_without_the_run_directory(tmp_path, inputs_known):
    """On a bare output directory a sample is grouped only when its parent structure exists."""
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    _write_fold_outputs(str(out_dir / "withsamples.pdb"), samples=2)   # cf-af3 writes the parent too
    _write_fold_outputs(str(out_dir / "lonely_sample7.pdb"))           # a pose that is merely named so
    if inputs_known:
        _declare_inputs(out_dir, ["withsamples", "lonely_sample7"])

    scores = collect_localfold_scores(str(out_dir))
    assert sorted(set(scores["input_description"])) == ["lonely_sample7", "withsamples"]
    assert sorted(scores[scores["input_description"] == "withsamples"]["sample"]) == [0, 1]
    assert scores[scores["input_description"] == "lonely_sample7"]["sample"].isna().all()


def test_collect_infers_the_poses_from_a_single_command_run(tmp_path):
    """cf-af2 writes no batch file; the jobstarter's command file names the poses."""
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    for name in ("design_0001", "design_0002"):
        _write_fold_outputs(str(out_dir / f"{name}.pdb"))
    (tmp_path / "LocalFold_1970-01-01_cmds").write_text("".join(
        f"/bin/cf-af2 --job=/inputs/{name}.json --out={out_dir}/{name}.pdb --model=model_1_ptm\n"
        for name in ("design_0001", "design_0002")
    ))
    scores = collect_localfold_scores(str(out_dir))
    assert sorted(scores["description"]) == ["design_0001_0001", "design_0002_0001"]


############################################ colliding pose names ############################################

def test_colliding_pose_names_are_refused(tmp_path):
    with pytest.raises(ValueError, match="'design' and 'design_0001'"):
        check_pose_name_collisions(["design", "design_0001", "other"])
    check_pose_name_collisions(["design_0001", "design_0002"])          # no parent submitted: fine
    check_pose_name_collisions(["design", "design_001", "design_00001"])  # not four digits: fine


def test_run_refuses_colliding_pose_names_before_folding(tmp_path):
    """The check costs nothing and must happen before any GPU time is spent."""
    jobstarter = _FakeJobStarter(max_cores=1)
    with pytest.raises(ValueError, match="'design' and 'design_0001'"):
        _runner(tmp_path).run(poses=_job_poses(tmp_path, names=("design", "design_0001")),
                              prefix="collide", model="ef2", jobstarter=jobstarter)
    assert jobstarter.cmds is None


def test_collect_refuses_to_overwrite_a_finished_fold(tmp_path):
    """Same collision reached through a direct call: refuse, and publish nothing."""
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    for name in ("design", "design_0001"):
        _write_fold_outputs(str(out_dir / f"{name}.pdb"))
    _declare_inputs(out_dir, ["design", "design_0001"])

    with pytest.raises(ValueError, match="design_0001"):
        collect_localfold_scores(str(out_dir))
    assert (out_dir / "design_0001.pdb").is_file() and not (out_dir / "design_0001.pdb").is_symlink()
    assert (out_dir / "design_0001.pdb").read_text() == "ATOM\n"        # the real fold is untouched


############################################ end to end ############################################

def test_run_folds_poses_named_like_ranked_outputs(tmp_path):
    """The names a LigandMPNN step hands over (<parent>_0001) fold and collect."""
    poses = _job_poses(tmp_path, names=("design_0001", "design_0002"))
    poses = _runner(tmp_path).run(poses=poses, prefix="named", model="ef2.1-fast",
                                  jobstarter=_FakeJobStarter(max_cores=1))

    assert sorted(poses.df["poses_description"]) == ["design_0001_0001", "design_0002_0001"]
    assert poses.df["named_plddt"].notna().all()
    assert os.path.isfile(os.path.join(str(tmp_path), "runs", "named", f"LocalFold_scores.{poses.storage_format}"))


def test_run_says_what_it_found_when_nothing_is_collected(tmp_path):
    """Structures but no confidence files: the error counts both, so the cause is visible."""
    poses = _job_poses(tmp_path, names=("design_0001", "design_0002"))
    with pytest.raises(RuntimeError, match=r"2 \.pdb file\(s\) and 0 \*_summary_confidences\.json"):
        _runner(tmp_path).run(poses=poses, prefix="bare", model="ef2",
                              jobstarter=_StructureOnlyJobStarter(max_cores=1))
