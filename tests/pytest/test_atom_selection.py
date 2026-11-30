import ast

import pytest

from protflow.residues import AtomSelection, ResidueSelection


def _pdb_line(record, serial, atom_name, resname, chain, resseq, x, y, z, element):
    return (
        f"{record:<6}{serial:>5} {atom_name:<4} {resname:>3} {chain}{resseq:>4}    "
        f"{x:>8.3f}{y:>8.3f}{z:>8.3f}{1.0:>6.2f}{20.0:>6.2f}           {element:>2}"
    )


def _write_test_pdb(tmp_path):
    lines = [
        _pdb_line("ATOM", 1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, "N"),
        _pdb_line("ATOM", 2, "CA", "ALA", "A", 1, 1.0, 0.0, 0.0, "C"),
        _pdb_line("ATOM", 3, "C", "ALA", "A", 1, 2.0, 0.0, 0.0, "C"),
        _pdb_line("ATOM", 4, "O", "ALA", "A", 1, 3.0, 0.0, 0.0, "O"),
        _pdb_line("ATOM", 5, "CB", "ALA", "A", 1, 1.0, 1.0, 0.0, "C"),
        _pdb_line("ATOM", 6, "N", "ASN", "A", 2, 4.0, 0.0, 0.0, "N"),
        _pdb_line("ATOM", 7, "CA", "ASN", "A", 2, 5.0, 0.0, 0.0, "C"),
        _pdb_line("ATOM", 8, "C", "ASN", "A", 2, 6.0, 0.0, 0.0, "C"),
        _pdb_line("ATOM", 9, "O", "ASN", "A", 2, 7.0, 0.0, 0.0, "O"),
        _pdb_line("ATOM", 10, "CB", "ASN", "A", 2, 5.0, 1.0, 0.0, "C"),
        _pdb_line("ATOM", 11, "CG", "ASN", "A", 2, 5.0, 2.0, 0.0, "C"),
        _pdb_line("ATOM", 12, "OD1", "ASN", "A", 2, 4.0, 2.0, 0.0, "O"),
        _pdb_line("ATOM", 13, "ND2", "ASN", "A", 2, 6.0, 2.0, 0.0, "N"),
        _pdb_line("HETATM", 14, "C1", "LIG", "Z", 9, 0.0, 2.0, 0.0, "C"),
        _pdb_line("HETATM", 15, "O1", "LIG", "Z", 9, 1.0, 2.0, 0.0, "O"),
        "TER",
        "END",
    ]
    pdb_path = tmp_path / "selection_input.pdb"
    pdb_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pdb_path


def test_atom_selection_add_and_subtract_preserve_order():
    first = AtomSelection.from_list([("A", 1, "N"), ("A", 1, "CA")])
    second = AtomSelection.from_list([("A", 1, "CA"), ("A", 1, "C")])

    assert (first + second).to_tuple() == (("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C"))
    assert (first - second).to_tuple() == (("A", 1, "N"),)


def test_residue_selection_from_atomselection_preserves_first_atom_order():
    atom_selection = AtomSelection.from_list(
        [
            ("B", 3, "CB"),
            ("A", 1, "N"),
            ("B", 3, "CA"),
            ("A", 2, "CA"),
            ("A", 1, "CA"),
            ("Z", ("H_LIG", 9, " "), "C1"),
            ("A", 2, "C"),
        ]
    )

    selection = ResidueSelection.from_atomselection(atom_selection)

    assert selection.residues == (("B", 3), ("A", 1), ("A", 2), ("Z", 9))


def test_from_dict_parses_rfd3_input_selection_without_pose_when_atoms_explicit():
    selection = AtomSelection.from_dict({"A1-2": "BKBN", "B5": ["N", "CA"]})

    assert selection.to_tuple() == (
        ("A", 1, "N"),
        ("A", 1, "CA"),
        ("A", 1, "C"),
        ("A", 1, "O"),
        ("A", 2, "N"),
        ("A", 2, "CA"),
        ("A", 2, "C"),
        ("A", 2, "O"),
        ("B", 5, "N"),
        ("B", 5, "CA"),
    )


def test_from_dict_parses_nested_chain_residue_atom_mapping():
    selection = AtomSelection.from_dict({"A": {1: ["N", "CA"], 2: "C,O"}})

    assert selection.to_tuple() == (
        ("A", 1, "N"),
        ("A", 1, "CA"),
        ("A", 2, "C"),
        ("A", 2, "O"),
    )


def test_from_rfd3_contig_expands_structure_atoms_and_ligand_index(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)

    selection = AtomSelection.from_rfd3_contig("10-20,A1-2,/0,Z9", pose=pdb_path)

    assert ("A", 1, "N") in selection.to_tuple()
    assert ("A", 2, "ND2") in selection.to_tuple()
    assert ("Z", ("H_LIG", 9, " "), "C1") in selection.to_tuple()
    assert ("Z", ("H_LIG", 9, " "), "O1") in selection.to_tuple()


def test_from_rfd3_input_spec_parses_selection_fields_and_ligand(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)
    input_spec = {
        "input": str(pdb_path),
        "contig": "A1-2,/0,20",
        "unindex": "A2",
        "select_fixed_atoms": {"A1": "BKBN", "LIG": "C1,O1"},
        "select_hbond_donor": {"A2": "TIP"},
        "select_hotspots": False,
        "ligand": "LIG",
    }

    selections = AtomSelection.from_rfd3_input_spec(input_spec)

    assert selections["select_fixed_atoms"].to_tuple() == (
        ("A", 1, "N"),
        ("A", 1, "CA"),
        ("A", 1, "C"),
        ("A", 1, "O"),
        ("Z", ("H_LIG", 9, " "), "C1"),
        ("Z", ("H_LIG", 9, " "), "O1"),
    )
    assert selections["select_hbond_donor"].to_tuple() == (
        ("A", 2, "CB"),
        ("A", 2, "CG"),
        ("A", 2, "OD1"),
        ("A", 2, "ND2"),
    )
    assert selections["select_hotspots"].to_tuple() == ()
    assert selections["ligand"].to_tuple() == (
        ("Z", ("H_LIG", 9, " "), "C1"),
        ("Z", ("H_LIG", 9, " "), "O1"),
    )
    assert selections["ligands"].to_tuple() == selections["ligand"].to_tuple()
    assert selections["ligands_fixed_atoms"].to_tuple() == (
        ("Z", ("H_LIG", 9, " "), "C1"),
        ("Z", ("H_LIG", 9, " "), "O1"),
    )


def test_from_rfd3_input_spec_derives_fixed_motif_atoms_from_unindex_sequence_and_fixed_overrides(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)
    input_spec = {
        "input": str(pdb_path),
        "unindex": "A1-2",
        "select_fixed_atoms": {"A1": "BKBN"},
        "select_unfixed_sequence": "A2",
    }

    selections = AtomSelection.from_rfd3_input_spec(input_spec)

    expected = (
        ("A", 1, "N"),
        ("A", 1, "CA"),
        ("A", 1, "C"),
        ("A", 1, "O"),
        ("A", 2, "N"),
        ("A", 2, "CA"),
        ("A", 2, "C"),
        ("A", 2, "O"),
    )
    assert selections["fixed_motif_atoms"].to_tuple() == expected
    assert selections["fixed_motif_atoms_with_ligand"].to_tuple() == expected


def test_from_rfd3_input_spec_derives_fixed_motif_atoms_with_ligand_fixed_overrides(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)
    input_spec = {
        "input": str(pdb_path),
        "unindex": "A2",
        "select_fixed_atoms": {"LIG": "C1"},
        "ligand": "LIG",
    }

    selections = AtomSelection.from_rfd3_input_spec(input_spec)

    fixed_motif_atoms = (
        ("A", 2, "N"),
        ("A", 2, "CA"),
        ("A", 2, "C"),
        ("A", 2, "O"),
        ("A", 2, "CB"),
        ("A", 2, "CG"),
        ("A", 2, "OD1"),
        ("A", 2, "ND2"),
    )
    assert selections["fixed_motif_atoms"].to_tuple() == fixed_motif_atoms
    assert selections["fixed_motif_atoms_with_ligand"].to_tuple() == fixed_motif_atoms + (
        ("Z", ("H_LIG", 9, " "), "C1"),
    )
    assert selections["ligand"].to_tuple() == (
        ("Z", ("H_LIG", 9, " "), "C1"),
        ("Z", ("H_LIG", 9, " "), "O1"),
    )
    assert selections["ligands"].to_tuple() == selections["ligand"].to_tuple()
    assert selections["ligands_fixed_atoms"].to_tuple() == (
        ("Z", ("H_LIG", 9, " "), "C1"),
    )


def test_from_rfd3_input_spec_derived_fixed_motif_atoms_respect_select_fixed_atoms_false(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)
    input_spec = {
        "input": str(pdb_path),
        "unindex": "A1",
        "select_fixed_atoms": False,
        "ligand": "LIG",
    }

    selections = AtomSelection.from_rfd3_input_spec(input_spec)

    assert selections["fixed_motif_atoms"].to_tuple() == ()
    assert selections["fixed_motif_atoms_with_ligand"].to_tuple() == ()
    assert selections["ligands"].to_tuple() == (
        ("Z", ("H_LIG", 9, " "), "C1"),
        ("Z", ("H_LIG", 9, " "), "O1"),
    )
    assert selections["ligands_fixed_atoms"].to_tuple() == ()


# --------------------------------------------------------------------------- #
#                           AtomWorks query conversion                         #
# --------------------------------------------------------------------------- #

def test_residue_selection_to_atomworks_query_compresses_ranges():
    assert ResidueSelection(["A1", "A2", "A3", "A10"]).to_atomworks_query() == "sel('A/*/[1-3, 10]')"


def test_residue_selection_to_atomworks_query_combines_chains_with_or():
    query = ResidueSelection(["A1", "A2", "B7"]).to_atomworks_query()
    assert query == "(sel('A/*/[1-2]') or sel('B/*/[7]'))"


def test_residue_selection_to_atomworks_query_is_order_independent():
    assert (
        ResidueSelection(["A10", "A2", "A1", "A3"]).to_atomworks_query()
        == ResidueSelection(["A1", "A2", "A3", "A10"]).to_atomworks_query()
    )


def test_atom_selection_to_atomworks_query_groups_residues_sharing_an_atom_set():
    selection = AtomSelection([("A", 5, "CA"), ("A", 5, "N"), ("A", 6, "CA"), ("A", 6, "N")])
    assert selection.to_atomworks_query() == "sel('A/*/[5-6]/[CA,N]')"


def test_atom_selection_to_atomworks_query_keeps_distinct_atom_sets_separate():
    selection = AtomSelection([("A", 5, "CA"), ("B", 9, "OD1")])
    assert selection.to_atomworks_query() == "(sel('A/*/[5]/[CA]') or sel('B/*/[9]/[OD1]'))"


def test_atom_selection_to_atomworks_query_deduplicates_atom_names():
    selection = AtomSelection([("A", 5, "CA"), ("A", 5, "CA"), ("A", 5, "N")])
    assert selection.to_atomworks_query() == "sel('A/*/[5]/[CA,N]')"


def test_atom_selection_to_atomworks_query_handles_biopython_style_ids():
    """Full BioPython ids carry a hetero flag and insertion code."""
    selection = AtomSelection([("Z", ("H_LIG", 9, " "), "C1"), ("Z", ("H_LIG", 9, " "), "O1")])
    assert selection.to_atomworks_query() == "sel('Z/*/[9]/[C1,O1]')"


@pytest.mark.parametrize("selection", [
    ResidueSelection(["A1", "A2", "A3", "A10"]),
    ResidueSelection(["A1", "B7"]),
    AtomSelection([("A", 5, "CA"), ("B", 9, "OD1")]),
    AtomSelection([("A", 5, "CA"), ("A", 5, "N")]),
])
def test_atomworks_queries_parse_as_python_expressions(selection):
    """AtomWorks evaluates a query with ast.parse(query, mode='eval')."""
    ast.parse(selection.to_atomworks_query(), mode="eval")


@pytest.mark.parametrize("selection", [ResidueSelection([]), AtomSelection([])])
def test_empty_selections_cannot_be_converted(selection):
    with pytest.raises(ValueError):
        selection.to_atomworks_query()


_CUSTOM_TIP_ATOMS = {
    "ALA": ("CB", "CA", "N"),
    "ASN": ("OD1", "ND2", "CG"),
}


def test_from_resname_atom_map_selects_mapped_atoms_in_map_order(tmp_path):
    """Atoms follow the order given in the map, not the order in the structure."""
    pdb_path = _write_test_pdb(tmp_path)

    selection = AtomSelection.from_resname_atom_map(_CUSTOM_TIP_ATOMS, pose=pdb_path, res_selection="A1-2")

    assert selection.to_tuple() == (
        ("A", 1, "CB"),
        ("A", 1, "CA"),
        ("A", 1, "N"),
        ("A", 2, "OD1"),
        ("A", 2, "ND2"),
        ("A", 2, "CG"),
    )


def test_from_resname_atom_map_accepts_residue_selection(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)

    selection = AtomSelection.from_resname_atom_map(
        _CUSTOM_TIP_ATOMS,
        pose=pdb_path,
        res_selection=ResidueSelection(["A2"]),
    )

    assert selection.to_tuple() == (("A", 2, "OD1"), ("A", 2, "ND2"), ("A", 2, "CG"))


def test_from_resname_atom_map_without_res_selection_covers_whole_pose(tmp_path):
    """Unmapped residues such as ligands are skipped when skip_unmapped is set."""
    pdb_path = _write_test_pdb(tmp_path)

    selection = AtomSelection.from_resname_atom_map(_CUSTOM_TIP_ATOMS, pose=pdb_path, skip_unmapped=True)

    assert selection.to_tuple() == (
        ("A", 1, "CB"),
        ("A", 1, "CA"),
        ("A", 1, "N"),
        ("A", 2, "OD1"),
        ("A", 2, "ND2"),
        ("A", 2, "CG"),
    )


def test_from_resname_atom_map_raises_for_unmapped_residue_name(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)

    with pytest.raises(ValueError, match="ASN"):
        AtomSelection.from_resname_atom_map({"ALA": ("CB",)}, pose=pdb_path, res_selection="A1-2")


def test_from_resname_atom_map_raises_for_missing_atoms(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)

    with pytest.raises(ValueError, match="CG1"):
        AtomSelection.from_resname_atom_map({"ALA": ("CB", "CG1")}, pose=pdb_path, res_selection="A1")


def test_from_resname_atom_map_can_skip_missing_atoms(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)

    selection = AtomSelection.from_resname_atom_map(
        {"ALA": ("CB", "CG1")},
        pose=pdb_path,
        res_selection="A1",
        skip_missing_atoms=True,
    )

    assert selection.to_tuple() == (("A", 1, "CB"),)


@pytest.mark.parametrize("atom_names,expected", [
    (("CB", "CA"), (("A", 1, "CB"), ("A", 1, "CA"))),
    ("CB,CA", (("A", 1, "CB"), ("A", 1, "CA"))),
    ("BKBN", (("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C"), ("A", 1, "O"))),
    (None, ()),
    ((), ()),
])
def test_from_resname_atom_map_accepts_atom_name_value_formats(tmp_path, atom_names, expected):
    """Map values may be sequences, comma-separated strings, or RFD3 aliases."""
    pdb_path = _write_test_pdb(tmp_path)

    selection = AtomSelection.from_resname_atom_map({"ALA": atom_names}, pose=pdb_path, res_selection="A1")

    assert selection.to_tuple() == expected


def test_from_resname_atom_map_matches_residue_names_case_insensitively(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)

    selection = AtomSelection.from_resname_atom_map({" ala ": ("CB",)}, pose=pdb_path, res_selection="A1")

    assert selection.to_tuple() == (("A", 1, "CB"),)


def test_from_resname_atom_map_selects_hetero_residues_by_name(tmp_path):
    """Ligands are addressable through their residue name, like other RFD3 components."""
    pdb_path = _write_test_pdb(tmp_path)

    selection = AtomSelection.from_resname_atom_map({"LIG": ("O1", "C1")}, pose=pdb_path, res_selection="LIG")

    assert selection.to_tuple() == (
        ("Z", ("H_LIG", 9, " "), "O1"),
        ("Z", ("H_LIG", 9, " "), "C1"),
    )


def test_from_resname_atom_map_requires_a_pose():
    with pytest.raises(ValueError, match="pose"):
        AtomSelection.from_resname_atom_map(_CUSTOM_TIP_ATOMS, pose=None, res_selection="A1")


def test_from_resname_atom_map_rejects_non_dict_atom_map(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)

    with pytest.raises(TypeError):
        AtomSelection.from_resname_atom_map(["CA", "CB"], pose=pdb_path, res_selection="A1")


def test_from_resname_atom_map_rejects_invalid_res_selection_type(tmp_path):
    pdb_path = _write_test_pdb(tmp_path)

    with pytest.raises(TypeError):
        AtomSelection.from_resname_atom_map(_CUSTOM_TIP_ATOMS, pose=pdb_path, res_selection=["A1"])
