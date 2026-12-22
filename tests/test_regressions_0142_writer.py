"""Input writer regressions fixed after 0.14.1, with the cases that must stay as they were."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cp2k_input_generator import cell_model as cm  # noqa: E402
from cp2k_input_generator import writer  # noqa: E402

from shared_fixtures import _FakeMol  # noqa: E402

CELL_OPT = writer.RUN_TYPES[2]
SMEARING = writer.SCF_SOLVERS[1]
MESH, SPACING = writer.KPOINT_MODES[1], writer.KPOINT_MODES[2]


def _crystal(lengths, angles, sites, source="cif"):
    lattice = cm.cell_vectors(lengths, angles)
    atoms = tuple(
        cm.CellAtom(f"{element}{index}", element, np.array(fract, float), np.array(fract, float) @ lattice)
        for index, (element, fract) in enumerate(sites, start=1)
    )
    return cm.Cell("crystal", lengths, angles, lattice, atoms, source=source)


@pytest.fixture
def water():
    return cm.cell_from_molecule(
        ["O", "H", "H"], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], padding=6.0
    )


@pytest.fixture
def silicon():
    """Two atoms in a cube: bulk, with an even number of electrons."""
    return _crystal((4.0,) * 3, (90.0,) * 3, [("Si", (0, 0, 0)), ("Si", (0.5, 0.5, 0.5))])


@pytest.fixture
def graphene():
    return _crystal(
        (2.46, 2.46, 20.0), (90.0, 90.0, 120.0), [("C", (0, 0, 0.5)), ("C", (1 / 3, 2 / 3, 0.5))]
    )


def _value(text, keyword):
    """The value of the only line that starts with ``keyword``, None without one."""
    lines = [line.split(None, 1) for line in text.splitlines()]
    values = [(line + [""])[1] for line in lines if line and line[0] == keyword]
    assert len(values) <= 1
    return values[0] if values else None


def _warned(cell, settings, *parts):
    return any(all(p in message for p in parts) for message in writer.validate(cell, settings))


# -- CELL_OPT -----------------------------------------------------------------


def test_cell_opt_writes_the_stress_tensor(silicon):
    text = writer.build_input(silicon, {"run_type": CELL_OPT})
    head = text.split("&FORCE_EVAL")[1].split("&DFT")[0]
    assert "STRESS_TENSOR ANALYTICAL" in head
    assert "CONSTRAINT" not in text


def test_other_runs_write_no_stress_tensor(silicon):
    assert "STRESS_TENSOR" not in writer.build_input(silicon, {"run_type": writer.RUN_TYPES[1]})


@pytest.mark.parametrize("alpha", [90.0, 80.0])
def test_cell_opt_keeps_the_vacuum_of_a_slab(alpha):
    """CONSTRAINT Z fixes the whole c vector, so it also holds for a tilted c."""
    slab = _crystal((4.0, 4.0, 20.0), (alpha, 90.0, 90.0), [("Si", (0, 0, 0)), ("Si", (0.5, 0.5, 0.1))])
    text = writer.build_input(slab, {"run_type": CELL_OPT})
    assert "CONSTRAINT Z" in text.split("&CELL_OPT")[1].split("&END CELL_OPT")[0]
    assert _warned(slab, {"run_type": CELL_OPT}, "CONSTRAINT Z")
    assert "CONSTRAINT" not in writer.build_input(slab, {"run_type": writer.RUN_TYPES[1]})


def test_cell_opt_warns_about_a_vacuum_that_is_not_along_c():
    slab = _crystal((20.0, 4.0, 4.0), (90.0,) * 3, [("Si", (0, 0, 0)), ("Si", (0.1, 0.5, 0.5))])
    assert "CONSTRAINT" not in writer.build_input(slab, {"run_type": CELL_OPT})
    assert _warned(slab, {"run_type": CELL_OPT}, "vacuum along a")


def test_cell_opt_of_a_boxed_molecule_is_flagged(water):
    assert _warned(water, {"run_type": CELL_OPT}, "GEO_OPT", "molecule")
    assert not _warned(water, {"run_type": writer.RUN_TYPES[1]}, "GEO_OPT")


def test_cell_opt_with_a_partial_periodicity(silicon):
    assert _warned(silicon, {"run_type": CELL_OPT, "periodic": "XY"}, "2026.1", "PERIODIC XY")
    with pytest.raises(ValueError, match="stress tensor"):
        writer.build_input(silicon, {"run_type": CELL_OPT, "periodic": "Z"})


# -- periodicity ----------------------------------------------------------------


def test_one_dimensional_electrostatics_are_described_honestly(silicon):
    assert _warned(silicon, {"periodic": "Z"}, "&POISSON", "does not decouple")
    assert not _warned(silicon, {"periodic": "XZ"}, "does not decouple")


def test_one_dimension_needs_an_orthorhombic_cell(graphene, silicon):
    with pytest.raises(ValueError, match="orthorhombic"):
        writer.build_input(graphene, {"periodic": "Z"})
    writer.build_input(silicon, {"periodic": "Z"})


def test_martyna_tuckerman_needs_a_rectangular_box(graphene, silicon):
    assert _warned(graphene, {"periodic": "NONE"}, "non-orthorhombic")
    assert not _warned(silicon, {"periodic": "NONE"}, "non-orthorhombic")


@pytest.mark.parametrize("source", ["cif", "cif_viewer", "molecule_cell"])
def test_a_crystal_cut_by_periodic_is_flagged(source):
    bulk = _crystal((4.0,) * 3, (90.0,) * 3, [("Si", (0, 0, 0)), ("Si", (0.5, 0.5, 0.5))], source)
    assert _warned(bulk, {"periodic": "NONE"}, "cuts the crystal along a, b and c")
    assert _warned(bulk, {"periodic": "XY"}, "cuts the crystal along c")
    assert not _warned(bulk, {"periodic": "XYZ"}, "cuts the crystal")


def test_a_direction_with_vacuum_may_be_non_periodic(graphene, water):
    assert not _warned(graphene, {"periodic": "XY"}, "cuts the crystal")
    assert not _warned(water, {"periodic": "NONE"}, "cuts the crystal")


# -- k-points -------------------------------------------------------------------


def _scheme(cell, **settings):
    return _value(writer.build_input(cell, {"scf_solver": SMEARING, **settings}), "SCHEME")


def test_automatic_mesh_is_odd_on_a_hexagonal_lattice(graphene):
    """Even Monkhorst-Pack meshes miss Gamma and lose the threefold axis."""
    settings = {"kpoint_mode": SPACING, "kspacing": 0.04}
    assert _scheme(graphene, **settings) == "MONKHORST-PACK 13 13 1"
    assert _warned(graphene, settings, "12 x 12 x 1", "13 x 13 x 1")


def test_automatic_mesh_is_odd_on_a_primitive_fcc_lattice():
    fcc = _crystal((2.86,) * 3, (60.0,) * 3, [("Al", (0, 0, 0))])
    assert _scheme(fcc, kpoint_mode=SPACING, kspacing=0.055) == "MONKHORST-PACK 9 9 9"


def test_automatic_mesh_of_a_cubic_lattice_stays_even(silicon):
    assert _scheme(silicon, kpoint_mode=SPACING, kspacing=0.0625) == "MONKHORST-PACK 4 4 4"


def test_a_typed_even_mesh_is_kept_with_a_warning(graphene, silicon):
    settings = {"kpoint_mode": MESH, "kmesh": [6, 6, 1]}
    assert _scheme(graphene, **settings) == "MONKHORST-PACK 6 6 1"
    assert _warned(graphene, settings, "7 x 7 x 1", "6 x 6 x 1")
    assert not _warned(graphene, {"kpoint_mode": MESH, "kmesh": [7, 7, 1]}, "even Monkhorst-Pack")
    assert not _warned(silicon, {"kpoint_mode": MESH, "kmesh": [6, 6, 6]}, "even Monkhorst-Pack")


def test_a_changed_third_k_point_is_reported(graphene):
    settings = {"kpoint_mode": MESH, "kmesh": [5, 5, 3]}
    assert _scheme(graphene, **settings) == "MONKHORST-PACK 5 5 1"
    assert _warned(graphene, settings, "from 3 to 1")
    settings["slab_kpoints_c1"] = False
    assert _scheme(graphene, **settings) == "MONKHORST-PACK 5 5 3"
    assert not _warned(graphene, settings, "from 3 to 1")


def test_one_k_point_along_a_non_periodic_direction(silicon, water):
    settings = {"kpoint_mode": MESH, "kmesh": [4, 4, 4], "periodic": "X"}
    assert _scheme(silicon, **settings) == "MONKHORST-PACK 4 1 1"
    assert _warned(silicon, settings, "along b and c")
    settings["periodic"] = "NONE"
    assert _scheme(water, **settings) is None


def test_a_molecule_sampled_by_a_mesh_is_flagged(water, silicon):
    settings = {"kpoint_mode": MESH, "kmesh": [2, 2, 2]}
    assert _warned(water, settings, "A molecule in a vacuum box", "2 x 2 x 2")
    assert not _warned(silicon, settings, "A molecule in a vacuum box")


def test_kpoints_with_ot_say_that_cp2k_stops(silicon):
    assert _warned(silicon, {"kpoint_mode": MESH}, "2026.1 stop", "diagonalisation")


# -- dispersion -----------------------------------------------------------------


@pytest.mark.parametrize("vdw", writer.VDW_OPTIONS[1:])
def test_bp_dispersion_uses_the_name_cp2k_knows(silicon, vdw):
    text = writer.build_input(silicon, {"functional": "BP", "vdw": vdw})
    assert _value(text, "REFERENCE_FUNCTIONAL") == "BP86"
    assert "&XC_FUNCTIONAL BP\n" in text


@pytest.mark.parametrize("vdw", writer.VDW_OPTIONS[1:])
def test_lda_with_dispersion_is_refused(silicon, vdw):
    with pytest.raises(ValueError, match="PADE"):
        writer.build_input(silicon, {"functional": "PADE (LDA)", "vdw": vdw})


def test_d2_beyond_xenon_is_refused():
    gold = _crystal((2.88,) * 3, (60.0,) * 3, [("Au", (0, 0, 0))])
    with pytest.raises(ValueError, match="DFT-D3"):
        writer.build_input(gold, {"vdw": "DFT-D2"})
    writer.build_input(gold, {"vdw": "DFT-D3"})


# -- basis sets and potentials ----------------------------------------------------


@pytest.fixture
def rutile_like():
    return _crystal((4.0,) * 3, (90.0,) * 3, [("Ti", (0, 0, 0)), ("O", (0.5, 0.5, 0.0)), ("O", (0.5, 0, 0.5))])


def test_a_missing_basis_set_is_named(rutile_like):
    settings = {"basis_set": "TZV2P-MOLOPT-GTH"}
    assert _warned(rutile_like, settings, "TZV2P-MOLOPT-GTH for Ti,", "DZVP-MOLOPT-SR-GTH exists")
    assert "TZV2P-MOLOPT-GTH" in writer.build_input(rutile_like, settings)  # a warning only
    assert not _warned(rutile_like, {}, "BASIS_MOLOPT")
    assert not _warned(rutile_like, {**settings, "basis_file": "MY_BASIS"}, "CP2K will stop")


def test_the_lanthanides_have_no_offered_basis_set():
    cerium = _crystal((3.0,) * 3, (90.0,) * 3, [("Ce", (0, 0, 0))])
    assert _warned(cerium, {}, "for Ce,", "No basis set offered here")


def test_a_missing_potential_is_named():
    platinum = _crystal((2.77,) * 3, (60.0,) * 3, [("Pt", (0, 0, 0))])
    for functional in ("BLYP", "B3LYP", "BP"):
        assert _warned(platinum, {"functional": functional}, "for Pt,", "GTH-PBE exists")
    for functional in ("PBE", "PBE0", "PADE (LDA)"):
        assert not _warned(platinum, {"functional": functional}, "GTH_POTENTIALS")


# -- charge and spin --------------------------------------------------------------


def test_an_odd_number_of_electrons_without_uks(water):
    assert _warned(water, {"charge": 1}, "odd", "UKS")
    assert not _warned(water, {"charge": 1, "multiplicity": 2}, "CP2K will stop")
    assert not _warned(water, {"charge": 1, "scf_solver": SMEARING}, "CP2K will stop")
    assert not _warned(water, {}, "CP2K will stop")


@pytest.mark.parametrize("solver", writer.SCF_SOLVERS)
def test_an_impossible_multiplicity(water, solver):
    assert _warned(water, {"multiplicity": 2, "scf_solver": solver}, "MULTIPLICITY 2 is impossible")
    odd = {"charge": 1, "uks": True, "scf_solver": solver}
    assert _warned(water, odd, "MULTIPLICITY 1 is impossible")
    assert not _warned(water, {"multiplicity": 3, "scf_solver": solver}, "impossible")


def test_multiplicity_is_not_kept_with_smearing(water):
    assert _warned(water, {"multiplicity": 3, "scf_solver": SMEARING}, "FIXED_MAGNETIC_MOMENT 2")
    assert not _warned(water, {"multiplicity": 3}, "FIXED_MAGNETIC_MOMENT")


def test_a_non_magnetic_start_of_a_magnetic_element():
    iron = _crystal((2.87,) * 3, (90.0,) * 3, [("Fe", (0, 0, 0)), ("Fe", (0.5, 0.5, 0.5))])
    assert _warned(iron, {"uks": True}, "without a magnetic moment", "Fe")
    assert not _warned(iron, {"uks": True, "multiplicity": 5}, "without a magnetic moment")


class _Atom:
    def __init__(self, symbol, charge=0, radicals=0):
        self.symbol, self.charge, self.radicals = symbol, charge, radicals

    def GetSymbol(self):
        return self.symbol

    def HasProp(self, name):
        return False

    def GetFormalCharge(self):
        return self.charge

    def GetNumRadicalElectrons(self):
        return self.radicals


def _molecule(*atoms):
    mol = _FakeMol([a.symbol for a in atoms], [[1.2 * i, 0.0, 0.0] for i in range(len(atoms))])
    mol._atoms = list(atoms)
    return mol


def test_charge_and_multiplicity_are_summed_over_the_copies():
    mol = _molecule(_Atom("O", -1), _Atom("N", 0, 1), _Atom("O", -1))
    cell = cm.molecule_to_cell(mol)
    assert writer.cell_charge_and_multiplicity(mol, cell) == (-2, 2)
    assert writer.cell_charge_and_multiplicity(mol, cm.make_supercell(cell, [2, 2, 1])) == (-8, 5)


def test_a_charge_that_differs_from_the_molecule_is_flagged():
    mol = _molecule(_Atom("O", -1), _Atom("O", -1))
    cell = cm.molecule_to_cell(mol)
    messages = writer.molecule_charge_warnings(mol, cell, {"charge": 0})
    assert len(messages) == 1 and "-2" in messages[0] and "CHARGE is 0" in messages[0]
    assert writer.molecule_charge_warnings(mol, cell, {"charge": -2}) == []
    double = cm.make_supercell(cell, [2, 1, 1])
    assert "-4" in writer.molecule_charge_warnings(mol, double, {"charge": -2})[0]


def test_unpaired_electrons_of_the_molecule_are_flagged():
    radical = _molecule(_Atom("O", 0, 1), _Atom("H"))
    cell = cm.molecule_to_cell(radical)
    assert "MULTIPLICITY 2" in writer.molecule_charge_warnings(radical, cell, {})[0]
    double = cm.make_supercell(cell, [2, 1, 1])
    automatic = {"auto_charge": True, "multiplicity": 3}
    assert "ferromagnetic" in writer.molecule_charge_warnings(radical, double, automatic)[0]
    # A drawing without radicals says nothing about triplet O2.
    oxygen = _molecule(_Atom("O"), _Atom("O"))
    assert writer.molecule_charge_warnings(oxygen, cm.molecule_to_cell(oxygen), {"multiplicity": 3}) == []


def test_a_charge_typed_for_a_neutral_drawing_is_not_questioned():
    """An ion from an XYZ file has no formal charges; a molecule may be ionised on purpose."""
    water = _molecule(_Atom("O"), _Atom("H"), _Atom("H"))
    cell = cm.molecule_to_cell(water)
    assert writer.molecule_charge_warnings(water, cell, {"charge": 1, "multiplicity": 2}) == []
    nitric_oxide = _molecule(_Atom("N", 0, 1), _Atom("O"))
    cell = cm.molecule_to_cell(nitric_oxide)
    assert writer.molecule_charge_warnings(nitric_oxide, cell, {"charge": 1}) == []
    assert "MULTIPLICITY 2" in writer.molecule_charge_warnings(nitric_oxide, cell, {})[0]


# -- text -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "typed,written", [("", "cp2k"), ("   ", "cp2k"), (None, "cp2k"), (" my water ", "my_water"), ("si", "si")]
)
def test_project_is_one_word(water, typed, written):
    assert _value(writer.build_input(water, {"project": typed}), "PROJECT") == written
    assert writer.suggested_filename({"project": typed}) == f"{written}.inp"


@pytest.mark.parametrize("key,keyword", [("eps_scf", "EPS_SCF"), ("eps_default", "EPS_DEFAULT"), ("max_force", "MAX_FORCE")])
def test_thresholds_must_be_positive_numbers(water, key, keyword):
    settings = {"run_type": writer.RUN_TYPES[1], "outer_scf": False}
    text = writer.build_input(water, {**settings, key: "1.0D-8"})
    assert float(_value(text, keyword)) == 1e-8
    for bad in ("", "1,0e-8", "1e-", "nan", "inf", "0", "-1e-7", float("nan")):
        with pytest.raises(ValueError, match=keyword):
            writer.build_input(water, {**settings, key: bad})


def test_max_force_is_not_read_when_nothing_is_relaxed(water):
    assert "MAX_FORCE" not in writer.build_input(water, {"max_force": ""})
