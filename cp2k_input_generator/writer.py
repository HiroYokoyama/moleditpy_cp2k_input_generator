"""CP2K (Quickstep) input writer."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .cell_model import (
    Cell,
    kpoint_mesh_from_density,
    lattice_parameters,
    molecule_charge_and_multiplicity,
    reciprocal_lengths,
    looks_like_slab,
    sorted_by_species,
    structure_warnings,
    vacuum_gap,
)
from .elements import SYMBOLS, atomic_number

RUN_TYPES = (
    "ENERGY_FORCE (single point)",
    "GEO_OPT (relax ions)",
    "CELL_OPT (relax ions + cell)",
    "MD (molecular dynamics)",
)

FUNCTIONALS = ("PBE", "BLYP", "BP", "PADE (LDA)", "PBE0", "B3LYP")

BASIS_SETS = (
    "DZVP-MOLOPT-SR-GTH",
    "DZVP-MOLOPT-GTH",
    "TZVP-MOLOPT-GTH",
    "TZV2P-MOLOPT-GTH",
    "SZV-MOLOPT-SR-GTH",
)

SCF_SOLVERS = ("OT (insulator)", "Diagonalisation + smearing (metal)")

VDW_OPTIONS = ("None", "DFT-D3", "DFT-D3(BJ)", "DFT-D2")

PERIODICITY = ("XYZ", "XY", "XZ", "YZ", "X", "Y", "Z", "NONE")

KPOINT_MODES = ("Gamma point only", "Monkhorst-Pack mesh", "Automatic (spacing)")

# GTH_POTENTIALS lists its entries under a functional alias (e.g. "GTH-PBE"), which
# avoids guessing per-element valence counts. Not every alias covers every element:
# see _POTENTIAL_ELEMENTS.
_POTENTIAL_BY_FUNCTIONAL = {
    "PBE": "GTH-PBE",
    "BLYP": "GTH-BLYP",
    "BP": "GTH-BP",
    "PADE (LDA)": "GTH-PADE",
    "PBE0": "GTH-PBE",
    "B3LYP": "GTH-BLYP",
}

_XC_KEYWORD = {
    "PBE": "PBE",
    "BLYP": "BLYP",
    "BP": "BP",
    "PADE (LDA)": "PADE",
    "PBE0": "PBE0",
    "B3LYP": "B3LYP",
}

# REFERENCE_FUNCTIONAL has its own names: the D2/D3 tables know BP only as BP86 and
# have no entry for PADE (LDA) at all.
_VDW_REFERENCE = {**_XC_KEYWORD, "BP": "BP86", "PADE (LDA)": None}

# The elements CP2K's own data files hold each set for (BASIS_MOLOPT and GTH_POTENTIALS,
# the same in 7.1 to 2026.1). A missing one stops CP2K.
_H_TO_RN = frozenset(SYMBOLS[:86])
_LANTHANIDES = frozenset(SYMBOLS[56:71])  # La to Lu
_MOLOPT_LIGHT = frozenset("H C N O F Si P S Cl".split())
_BASIS_ELEMENTS = {
    "DZVP-MOLOPT-SR-GTH": _H_TO_RN - _LANTHANIDES,
    "SZV-MOLOPT-SR-GTH": _H_TO_RN - _LANTHANIDES,
    "DZVP-MOLOPT-GTH": _MOLOPT_LIGHT,
    "TZVP-MOLOPT-GTH": _MOLOPT_LIGHT,
    "TZV2P-MOLOPT-GTH": _MOLOPT_LIGHT,
}
_H_TO_KR = frozenset(SYMBOLS[:36])
_POTENTIAL_ELEMENTS = {
    "GTH-PBE": _H_TO_RN,
    "GTH-PADE": _H_TO_RN,
    "GTH-BLYP": _H_TO_KR | frozenset("Sr Y Zr Mo Ru Rh Pd Ag In Sb Te I Ba Ce Gd W Au Bi".split()),
    "GTH-BP": _H_TO_KR | frozenset("Zr Ru Te Cs".split()),
}

#: Elements that usually carry a moment; UKS alone does not start one.
_MAGNETIC = frozenset("Cr Mn Fe Co Ni Eu Gd Tb Dy Ho Er Tm".split())

#: Numbers typed as text: (settings key, CP2K keyword).
_POSITIVE_NUMBERS = (
    ("eps_scf", "EPS_SCF"),
    ("eps_default", "EPS_DEFAULT"),
    ("max_force", "MAX_FORCE"),
)

#: Empty space along an axis, in Angstrom, that counts as vacuum (as in looks_like_slab).
_VACUUM = 5.0

# The XC_FUNCTIONAL shortcut only supplies the DFT part of a hybrid; the manual
# is explicit that the exact-exchange parameters "are not set automatically",
# so an &HF section has to be written alongside it.
_HF_FRACTION = {"PBE0": 0.25, "B3LYP": 0.20}


def default_settings() -> Dict:
    return {
        "project": "cp2k",
        "run_type": RUN_TYPES[0],
        "print_level": "MEDIUM",
        "functional": "PBE",
        "basis_set": BASIS_SETS[0],
        "basis_file": "BASIS_MOLOPT",
        "potential_file": "GTH_POTENTIALS",
        "charge": 0,
        "multiplicity": 1,
        "uks": False,
        "cutoff": 400.0,
        "rel_cutoff": 60.0,
        "eps_default": 1e-12,
        "eps_scf": 1e-6,
        "max_scf": 50,
        "scf_solver": SCF_SOLVERS[0],
        "outer_scf": True,
        "smear_temperature": 300.0,
        "added_mos": 20,
        "vdw": VDW_OPTIONS[0],
        "hf_max_memory": 2000,
        "periodic": "XYZ",
        "scaled_coordinates": True,
        "kpoint_mode": KPOINT_MODES[0],
        "kmesh": [4, 4, 4],
        "kspacing": 0.03,
        "slab_kpoints_c1": True,
        "max_iter": 200,
        "max_force": 4.5e-4,
        "md_steps": 1000,
        "timestep": 0.5,
        "temperature": 300.0,
        "print_forces": True,
        "extra_dft": "",
        "supercell": [1, 1, 1],
        "padding": 6.0,
        "cubic_box": False,
    }


# --------------------------------------------------------------------------
# section tree
# --------------------------------------------------------------------------


class Section:
    """A CP2K ``&NAME ... &END NAME`` block."""

    def __init__(self, name: str, argument: str = ""):
        self.name = name.upper()
        self.argument = argument
        self.items: List[Union[Tuple[str, str], "Section"]] = []

    def keyword(self, key: str, value=None) -> "Section":
        self.items.append((key.upper(), "" if value is None else _format(value)))
        return self

    def entry(self, name: str, value: str) -> "Section":
        """A line whose first field is data, not a keyword — so it keeps its case.

        &COORD rows are matched against the &KIND names, and those are written
        as the element symbol, so "Fe" must not become "FE" here.
        """
        self.items.append((str(name), str(value)))
        return self

    def section(self, name: str, argument: str = "") -> "Section":
        child = Section(name, argument)
        self.items.append(child)
        return child

    def add(self, child: "Section") -> "Section":
        self.items.append(child)
        return child

    def raw(self, text: str) -> "Section":
        for line in str(text or "").splitlines():
            if line.strip():
                self.items.append((line.strip(), ""))
        return self

    def render(self, indent: int = 0) -> List[str]:
        pad = "  " * indent
        header = f"{pad}&{self.name}"
        if self.argument:
            header += f" {self.argument}"
        lines = [header]
        for item in self.items:
            if isinstance(item, Section):
                lines.extend(item.render(indent + 1))
            else:
                key, value = item
                lines.append(f"{pad}  {key} {value}".rstrip())
        lines.append(f"{pad}&END {self.name}")
        return lines

    def __str__(self) -> str:
        return "\n".join(self.render())


def _format(value) -> str:
    if isinstance(value, bool):
        return ".TRUE." if value else ".FALSE."
    if isinstance(value, float):
        if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
            mantissa, exponent = f"{value:.14E}".split("E")
            mantissa = mantissa.rstrip("0")
            whole, fraction = mantissa.split(".")
            return f"{whole}.{fraction.ljust(2, '0')}E{exponent}"
        return f"{value:.15g}"
    if isinstance(value, (list, tuple)):
        return " ".join(_format(item) for item in value)
    return str(value)


def _run_type(settings: Dict) -> str:
    return str(settings.get("run_type", RUN_TYPES[0])).split()[0]


def _periodic(settings: Dict) -> str:
    return str(settings.get("periodic", "XYZ")).upper()


def _uses_ot(settings: Dict) -> bool:
    return str(settings.get("scf_solver", SCF_SOLVERS[0])).startswith("OT")


def _project_name(settings: Dict) -> str:
    """PROJECT takes one word: CP2K stops at a blank or an empty value."""
    return "_".join(str(settings.get("project") or "").split()) or "cp2k"


def parse_number(value) -> float:
    """float() that also reads the Fortran exponent CP2K users type (1.0D-8)."""
    return float(str(value).lower().replace("d", "e"))


# --------------------------------------------------------------------------
# cell geometry
# --------------------------------------------------------------------------


def _gap_along(cell: Cell, axis: int) -> float:
    """Empty space across the faces that lattice vector ``axis`` connects, in Angstrom."""
    order = [(axis + 1) % 3, (axis + 2) % 3, axis]
    return vacuum_gap(replace(cell, lattice=np.asarray(cell.lattice, dtype=float)[order]))


def _open_axes(cell: Cell) -> List[int]:
    return [axis for axis in range(3) if _gap_along(cell, axis) >= _VACUUM]


def _is_orthorhombic(cell: Cell) -> bool:
    """CP2K's own test, a diagonal matrix, on the ten decimals written to &CELL."""
    lattice = np.round(np.asarray(cell.lattice, dtype=float), 10)
    return not np.any(lattice - np.diag(np.diag(lattice)))


def _hexagonal_axes(cell: Cell) -> List[int]:
    """Axes that form a pair of equal length at 60 or 120 degrees.

    Hexagonal layers have one such pair, the primitive fcc cell has them all.
    """
    try:
        lengths, (alpha, beta, gamma) = lattice_parameters(cell.lattice)
    except ValueError:
        return []
    axes = set()
    for i, j, angle in ((1, 2, alpha), (0, 2, beta), (0, 1, gamma)):
        equal = abs(lengths[i] - lengths[j]) < 0.01 * lengths[i]
        if equal and min(abs(angle - 60.0), abs(angle - 120.0)) < 0.5:
            axes.update((i, j))
    return sorted(axes)


def _is_boxed_molecule(cell: Cell) -> bool:
    return cell.source == "molecule" or len(_open_axes(cell)) == 3


def _keeps_vacuum(cell: Cell, settings: Dict) -> bool:
    """True when CELL_OPT must not touch c, because it holds a slab's vacuum."""
    return (
        _run_type(settings) == "CELL_OPT"
        and _periodic(settings) in ("XYZ", "XY")
        and looks_like_slab(cell, _VACUUM)
        and not _is_boxed_molecule(cell)
    )


def _axis_names(axes: Sequence[int]) -> str:
    names = ["abc"[axis] for axis in axes]
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


# --------------------------------------------------------------------------
# charge and spin
# --------------------------------------------------------------------------


def cell_charge_and_multiplicity(mol, cell: Cell) -> Tuple[int, int]:
    """Formal charge and multiplicity of the molecule ``cell`` was built from.

    Counted over the atoms of the cell, so a supercell holds the charge of every
    copy. The unpaired electrons of the copies are added up too, i.e. taken as
    parallel: copies * (M - 1) + 1.
    """
    if mol is None:
        raise ValueError("No molecule is loaded.")
    indices = [atom.source_index for atom in cell.atoms]
    if any(index is None or index >= mol.GetNumAtoms() for index in indices):
        raise ValueError("The cell was not built from this molecule.")
    return molecule_charge_and_multiplicity(
        SimpleNamespace(
            GetNumAtoms=lambda: len(indices),
            GetAtomWithIdx=lambda i: mol.GetAtomWithIdx(indices[i]),
        )
    )


def molecule_charge_warnings(mol, cell: Cell, settings: Dict) -> List[str]:
    """CHARGE / MULTIPLICITY checked against the molecule the cell was built from."""
    try:
        charge, multiplicity = cell_charge_and_multiplicity(mol, cell)
    except (ValueError, AttributeError, TypeError):
        return []
    copies = len(cell.atoms) // max(1, len({atom.source_index for atom in cell.atoms}))
    if settings.get("auto_charge"):
        if copies > 1 and multiplicity > 1:
            return [
                f"MULTIPLICITY {multiplicity} takes the unpaired electrons of all {copies} copies "
                "of the molecule as parallel (ferromagnetic). Turn the automatic reading off "
                "and set another value if they should couple differently."
            ]
        return []
    hint = "Set it by hand or tick 'Read charge and multiplicity from the molecule' (DFT tab)."
    held = f"The {copies} copies of the molecule hold" if copies > 1 else "The molecule holds"
    messages = []
    typed = int(settings.get("charge", 0))
    # A neutral drawing says nothing against a typed charge: an ion read from an XYZ
    # file has no formal charges, and a neutral molecule may be ionised on purpose.
    if charge and charge != typed:
        messages.append(f"{held} a formal charge of {charge:+d}, but CHARGE is {typed}. {hint}")
    # A drawing without radicals says nothing about the spin of O2 or a metal complex,
    # and its radicals say nothing about another charge (NO drawn, NO+ calculated).
    if (
        multiplicity > 1
        and charge == typed
        and multiplicity != int(settings.get("multiplicity", 1))
    ):
        messages.append(
            f"{held} {multiplicity - 1} unpaired electron(s), i.e. MULTIPLICITY {multiplicity} "
            f"when parallel, but MULTIPLICITY is {int(settings.get('multiplicity', 1))}. {hint}"
        )
    return messages


def _electrons(cell: Cell, settings: Dict) -> Optional[int]:
    """Sum of the nuclear charges minus CHARGE, None when an element is unknown.

    CP2K counts valence electrons only, but every GTH core used here holds an even
    number, so odd or even is the same for both.
    """
    numbers = [atomic_number(atom.element) for atom in cell.atoms]
    if not numbers or None in numbers:
        return None
    return sum(numbers) - int(settings.get("charge", 0))


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------


def build_global(settings: Dict) -> Section:
    section = Section("GLOBAL")
    section.keyword("PROJECT", _project_name(settings))
    section.keyword("RUN_TYPE", _run_type(settings))
    section.keyword("PRINT_LEVEL", settings.get("print_level", "MEDIUM"))
    return section


def build_dft(cell: Cell, settings: Dict) -> Section:
    dft = Section("DFT")
    dft.keyword("BASIS_SET_FILE_NAME", settings.get("basis_file", "BASIS_MOLOPT"))
    dft.keyword("POTENTIAL_FILE_NAME", settings.get("potential_file", "GTH_POTENTIALS"))
    dft.keyword("CHARGE", int(settings.get("charge", 0)))
    dft.keyword("MULTIPLICITY", int(settings.get("multiplicity", 1)))
    if settings.get("uks") or int(settings.get("multiplicity", 1)) > 1:
        dft.keyword("UKS", True)

    dft.section("QS").keyword("EPS_DEFAULT", float(settings.get("eps_default", 1e-12)))

    mgrid = dft.section("MGRID")
    mgrid.keyword("CUTOFF", float(settings.get("cutoff", 400.0)))
    mgrid.keyword("REL_CUTOFF", float(settings.get("rel_cutoff", 60.0)))
    mgrid.keyword("NGRIDS", 4)

    poisson = build_poisson(settings)
    if poisson is not None:
        dft.add(poisson)
    dft.add(build_scf(settings))
    dft.add(build_xc(cell, settings))

    kpoints = build_kpoints(cell, settings)
    if kpoints is not None:
        dft.add(kpoints)

    dft.raw(settings.get("extra_dft", ""))
    return dft


#: Cell periodicities the Martyna-Tuckerman solver handles.
_MT_PERIODIC = ("NONE", "XY")


def build_poisson(settings: Dict) -> Optional[Section]:
    """&POISSON matching partial/nonperiodic &CELL, None when fully periodic.

    &CELL PERIODIC sets the neighbour lists only; the electrostatics follow
    &POISSON, which defaults to XYZ. Without this section a "non-periodic"
    molecule still interacts with its periodic images.
    """
    periodic = _periodic(settings)
    if periodic == "XYZ":
        return None
    if periodic not in PERIODICITY:
        raise ValueError(f"Unsupported periodicity: {periodic}")
    poisson = Section("POISSON")
    poisson.keyword("PERIODIC", periodic)
    poisson.keyword("PSOLVER", "MT" if periodic in _MT_PERIODIC else "ANALYTIC")
    return poisson


def build_scf(settings: Dict) -> Section:
    scf = Section("SCF")
    scf.keyword("SCF_GUESS", "ATOMIC")
    scf.keyword("EPS_SCF", float(settings.get("eps_scf", 1e-6)))
    scf.keyword("MAX_SCF", int(settings.get("max_scf", 50)))

    if settings.get("scf_solver", SCF_SOLVERS[0]).startswith("OT"):
        ot = scf.section("OT")
        ot.keyword("MINIMIZER", "DIIS")
        ot.keyword("PRECONDITIONER", "FULL_SINGLE_INVERSE")
        if settings.get("outer_scf", True):
            outer = scf.section("OUTER_SCF")
            outer.keyword("EPS_SCF", float(settings.get("eps_scf", 1e-6)))
            outer.keyword("MAX_SCF", 10)
    else:
        # OT cannot be combined with fractional occupations, so a smeared metal
        # run uses traditional diagonalisation plus extra empty states.
        scf.keyword("ADDED_MOS", int(settings.get("added_mos", 20)))
        scf.section("DIAGONALIZATION").keyword("ALGORITHM", "STANDARD")
        smear = scf.section("SMEAR", "ON")
        smear.keyword("METHOD", "FERMI_DIRAC")
        smear.keyword("ELECTRONIC_TEMPERATURE", f"[K] {float(settings.get('smear_temperature', 300.0)):g}")
        mixing = scf.section("MIXING", ".TRUE.")
        mixing.keyword("METHOD", "BROYDEN_MIXING")
        mixing.keyword("ALPHA", 0.2)
        mixing.keyword("NBROYDEN", 8)
    return scf


def hf_fraction(settings: Dict) -> float:
    """Exact-exchange fraction for the chosen functional, 0.0 if it is not a hybrid."""
    return _HF_FRACTION.get(str(settings.get("functional", "PBE")), 0.0)


def hf_cutoff_radius(cell: Cell) -> float:
    """Truncation radius for the periodic Coulomb operator, in Angstrom.

    The operator must fit inside the cell's inscribed sphere, so the limit is
    half the shortest distance between opposite faces, 1 / |b_i|. For a skewed
    cell that is shorter than half the shortest cell vector: a hexagonal
    a = 4 A cell allows 1.73 A, not 2. Capped at CP2K's usual 6 A.
    """
    try:
        widths = [1.0 / value for value in reciprocal_lengths(cell.lattice)]
    except (ValueError, ZeroDivisionError):
        widths = [float(length) for length in cell.lengths]
    return min(6.0, min(widths) / 2.0)


def build_hf(cell: Cell, settings: Dict) -> Optional[Section]:
    """&HF for a hybrid functional; None otherwise."""
    fraction = hf_fraction(settings)
    if fraction <= 0.0:
        return None

    hf = Section("HF")
    hf.keyword("FRACTION", fraction)
    hf.section("SCREENING").keyword("EPS_SCHWARZ", 1e-10)
    hf.section("MEMORY").keyword("MAX_MEMORY", int(settings.get("hf_max_memory", 2000)))
    periodic = str(settings.get("periodic", "XYZ")).upper() != "NONE"
    interaction = hf.section("INTERACTION_POTENTIAL")
    if periodic:
        # A bare 1/r operator does not converge under periodic boundary
        # conditions; CP2K's truncated operator is the standard replacement.
        interaction.keyword("POTENTIAL_TYPE", "TRUNCATED")
        interaction.keyword("CUTOFF_RADIUS", math.floor(hf_cutoff_radius(cell) * 1e8) / 1e8)
        interaction.keyword("T_C_G_DATA", "t_c_g.dat")
    else:
        interaction.keyword("POTENTIAL_TYPE", "COULOMB")
    return hf


def build_xc(cell: Cell, settings: Dict) -> Section:
    functional = settings.get("functional", "PBE")
    xc = Section("XC")
    xc.section("XC_FUNCTIONAL", _XC_KEYWORD.get(functional, "PBE"))

    hf = build_hf(cell, settings)
    if hf is not None:
        xc.add(hf)

    vdw = settings.get("vdw", "None")
    if vdw and vdw != "None":
        potential = xc.section("VDW_POTENTIAL")
        potential.keyword("POTENTIAL_TYPE", "PAIR_POTENTIAL")
        pair = potential.section("PAIR_POTENTIAL")
        if vdw == "DFT-D2":
            pair.keyword("TYPE", "DFTD2")
        else:
            pair.keyword("TYPE", "DFTD3(BJ)" if "BJ" in vdw else "DFTD3")
            pair.keyword("PARAMETER_FILE_NAME", "dftd3.dat")
        pair.keyword("REFERENCE_FUNCTIONAL", _VDW_REFERENCE.get(functional, "PBE"))
        pair.keyword("R_CUTOFF", 15.0)
    return xc


def build_kpoints(cell: Cell, settings: Dict) -> Optional[Section]:
    if settings.get("kpoint_mode", KPOINT_MODES[0]) == "Gamma point only":
        return None
    mesh = effective_mesh(cell, settings)
    if tuple(mesh) == (1, 1, 1):
        return None

    kpoints = Section("KPOINTS")
    kpoints.keyword("SCHEME", f"MONKHORST-PACK {mesh[0]} {mesh[1]} {mesh[2]}")
    kpoints.keyword("SYMMETRY", False)
    kpoints.keyword("FULL_GRID", False)
    return kpoints


def build_subsys(cell: Cell, settings: Dict) -> Section:
    subsys = Section("SUBSYS")

    cell_section = subsys.section("CELL")
    for name, vector in zip("ABC", cell.lattice):
        cell_section.keyword(name, " ".join(f"{float(value):.10f}" for value in vector))
    cell_section.keyword("PERIODIC", settings.get("periodic", "XYZ"))

    scaled = bool(settings.get("scaled_coordinates", True))
    coord = subsys.section("COORD")
    if scaled:
        coord.keyword("SCALED", True)
    atoms, counts = sorted_by_species(cell)
    for atom in atoms:
        values = atom.fract if scaled else atom.cart
        coord.entry(
            atom.element, " ".join(f"{float(value):.10f}" for value in values)
        )

    basis = settings.get("basis_set", BASIS_SETS[0])
    potential = _POTENTIAL_BY_FUNCTIONAL.get(settings.get("functional", "PBE"), "GTH-PBE")
    for element, _ in counts:
        kind = subsys.section("KIND", element)
        kind.keyword("BASIS_SET", basis)
        kind.keyword("POTENTIAL", potential)
    return subsys


def build_force_eval(cell: Cell, settings: Dict) -> Section:
    force_eval = Section("FORCE_EVAL")
    force_eval.keyword("METHOD", "Quickstep")
    if _run_type(settings) == "CELL_OPT":
        # The default is NONE, and CELL_OPT stops without a stress tensor.
        force_eval.keyword("STRESS_TENSOR", "ANALYTICAL")
    force_eval.add(build_dft(cell, settings))
    force_eval.add(build_subsys(cell, settings))
    if settings.get("print_forces", True):
        force_eval.section("PRINT").section("FORCES", "ON")
    return force_eval


def build_motion(cell: Cell, settings: Dict) -> Optional[Section]:
    run_type = _run_type(settings)
    if run_type == "ENERGY_FORCE":
        return None

    motion = Section("MOTION")
    if run_type in ("GEO_OPT", "CELL_OPT"):
        optimiser = motion.section(run_type)
        optimiser.keyword("OPTIMIZER", "BFGS")
        optimiser.keyword("MAX_ITER", int(settings.get("max_iter", 200)))
        optimiser.keyword("MAX_FORCE", float(settings.get("max_force", 4.5e-4)))
        if _keeps_vacuum(cell, settings):
            # Z fixes the whole c vector, not its z component only: CP2K works with
            # a along x and b in the xy plane, so the vacuum also stays for a tilted c.
            optimiser.keyword("CONSTRAINT", "Z")
    elif run_type == "MD":
        md = motion.section("MD")
        md.keyword("ENSEMBLE", "NVT")
        md.keyword("STEPS", int(settings.get("md_steps", 1000)))
        md.keyword("TIMESTEP", float(settings.get("timestep", 0.5)))
        md.keyword("TEMPERATURE", float(settings.get("temperature", 300.0)))
        thermostat = md.section("THERMOSTAT")
        thermostat.keyword("TYPE", "NOSE")
        thermostat.section("NOSE").keyword("TIMECON", 100.0)
    return motion


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------


def build_input(cell: Cell, settings: Optional[Dict] = None) -> str:
    settings = {**default_settings(), **(settings or {})}
    errors = input_errors(cell, settings)
    if errors:
        raise ValueError("\n".join(errors))
    for key, _ in _POSITIVE_NUMBERS:
        try:
            settings[key] = parse_number(settings[key])
        except ValueError:
            settings.pop(key)  # not written for this run type, or input_errors had it
    blocks: List[Section] = [build_global(settings), build_force_eval(cell, settings)]
    motion = build_motion(cell, settings)
    if motion is not None:
        blocks.append(motion)
    return "\n".join(str(block) for block in blocks) + "\n"


def build_preview(cell: Cell, settings: Optional[Dict] = None) -> str:
    return build_input(cell, settings)


def suggested_filename(settings: Optional[Dict] = None) -> str:
    settings = {**default_settings(), **(settings or {})}
    return f"{_project_name(settings)}.inp"


def kind_summary(cell: Cell, settings: Optional[Dict] = None) -> List[Tuple[str, str, str]]:
    """(element, basis set, potential) triples, for the UI."""
    settings = {**default_settings(), **(settings or {})}
    basis = settings.get("basis_set", BASIS_SETS[0])
    potential = _POTENTIAL_BY_FUNCTIONAL.get(settings.get("functional", "PBE"), "GTH-PBE")
    return [(element, basis, potential) for element, _ in sorted_by_species(cell)[1]]


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------


def effective_mesh(cell: Cell, settings: Dict) -> Tuple[int, int, int]:
    return _mesh_and_notes(cell, settings)[0]


def _mesh_and_notes(cell: Cell, settings: Dict) -> Tuple[Tuple[int, int, int], List[str]]:
    """The mesh that is written, and what was changed from the one asked for."""
    mode = settings.get("kpoint_mode", KPOINT_MODES[0])
    if mode == "Gamma point only":
        return (1, 1, 1), []
    automatic = mode == "Automatic (spacing)"
    if automatic:
        mesh = list(kpoint_mesh_from_density(cell, float(settings.get("kspacing", 0.03))))
    else:
        mesh = [max(1, int(value)) for value in settings.get("kmesh", [4, 4, 4])]
    notes = []

    periodic = _periodic(settings)
    closed = [axis for axis in range(3) if "XYZ"[axis] not in periodic and mesh[axis] > 1]
    if closed:
        for axis in closed:
            mesh[axis] = 1
        notes.append(
            f"PERIODIC {periodic}: one k-point is written along {_axis_names(closed)}, "
            "where the cell is not periodic."
        )
    if mesh[2] > 1 and looks_like_slab(cell) and settings.get("slab_kpoints_c1", True):
        notes.append(
            f"The third k-point was set from {mesh[2]} to 1: the cell has "
            f"{vacuum_gap(cell):.1f} A of empty space along c and is taken as a slab. For a "
            "bulk crystal untick 'For a slab, force the third k-point to 1' (DFT tab)."
        )
        mesh[2] = 1

    # An even Monkhorst-Pack mesh is shifted off Gamma, which on these lattices is not
    # symmetric: equivalent bonds come out different and give spurious forces.
    even = [axis for axis in _hexagonal_axes(cell) if mesh[axis] % 2 == 0]
    if even:
        odd = [n + 1 if axis in even else n for axis, n in enumerate(mesh)]
        before, after = (" x ".join(str(n) for n in values) for values in (mesh, odd))
        reason = (
            "On a lattice with a 60 or 120 degree angle an even Monkhorst-Pack mesh breaks the "
            "symmetry of the crystal and can give spurious forces."
        )
        if automatic:
            mesh = odd
            notes.append(f"The automatic {before} k-point mesh was raised to {after}. {reason}")
        else:
            notes.append(f"{reason} Use {after} instead of {before}.")
    return tuple(mesh), notes


def validate(cell: Cell, settings: Optional[Dict] = None) -> List[str]:
    """Warnings about setups that run but give wrong or wasteful answers."""
    settings = {**default_settings(), **(settings or {})}
    # A broken structure outranks every keyword warning below it.
    messages: List[str] = list(structure_warnings(cell))

    mesh, mesh_notes = _mesh_and_notes(cell, settings)
    uses_kpoints = max(mesh) > 1
    is_ot = _uses_ot(settings)

    if uses_kpoints and is_ot:
        messages.append(
            "k-points do not work with the OT solver: CP2K releases up to at least 2026.1 stop "
            "with \"OT not possible with kpoint calculations\". Choose the diagonalisation solver."
        )
    messages.extend(mesh_notes)
    if uses_kpoints and cell.source == "molecule":
        messages.append(
            f"A molecule in a vacuum box is sampled with a {mesh[0]} x {mesh[1]} x {mesh[2]} "
            "k-point mesh; the Gamma point is enough and far cheaper."
        )
    if looks_like_slab(cell) and mesh[2] > 1:
        messages.append(
            "The slab is sampled along the vacuum direction; set the third k-point to 1."
        )
    periodic = _periodic(settings)
    if cell.source == "molecule" and periodic == "XYZ":
        messages.append(
            "An isolated molecule is being treated as fully periodic — set PERIODIC to NONE, "
            "which also writes &POISSON PSOLVER MT, to remove the image interaction."
        )
    # Not for CELL_OPT, which stops with PERIODIC XY.
    if looks_like_slab(cell) and periodic == "XYZ" and _run_type(settings) != "CELL_OPT":
        messages.append(
            "For a charged or strongly polar slab consider PERIODIC XY, which writes &POISSON "
            "PSOLVER MT, so the vacuum is not periodic."
        )
    if periodic in _MT_PERIODIC:
        messages.append(
            "The Martyna-Tuckerman solver needs a box about twice the size of the charge "
            "density along every non-periodic direction — check the vacuum."
        )
    elif len(periodic) == 1:
        messages.append(
            f"PERIODIC {periodic}: CP2K's ANALYTIC &POISSON solver does not decouple the images "
            "across the vacuum, the electrostatics are practically those of PERIODIC XYZ. "
            "Converge the result with the size of the box, above all for a polar wire."
        )
    elif periodic != "XYZ":
        messages.append(
            f"PERIODIC {periodic} uses the ANALYTIC &POISSON solver; its slow convergence "
            "requires checking the vacuum and grid cutoffs."
        )

    if periodic == "NONE" and not _is_orthorhombic(cell):
        messages.append(
            "The Martyna-Tuckerman solver assumes a rectangular box, so PERIODIC NONE in this "
            "non-orthorhombic cell gives wrong electrostatics."
        )
    if cell.source in ("cif", "cif_viewer", "molecule_cell"):
        cut = [
            axis for axis in range(3)
            if "XYZ"[axis] not in periodic and _gap_along(cell, axis) < _VACUUM
        ]
        if cut:
            messages.append(
                f"PERIODIC {periodic} cuts the crystal along {_axis_names(cut)}, where the cell "
                "has no vacuum. Set PERIODIC to XYZ for a bulk crystal."
            )
    messages.extend(_cell_opt_warnings(cell, settings))
    messages.extend(_data_file_warnings(cell, settings))

    cutoff = float(settings.get("cutoff", 400.0))
    rel_cutoff = float(settings.get("rel_cutoff", 60.0))
    if cutoff < 300.0:
        messages.append(
            f"CUTOFF = {cutoff:g} Ry is low for MOLOPT/GTH; 400-600 Ry is typical and must be "
            "converged together with REL_CUTOFF."
        )
    if rel_cutoff < 40.0:
        messages.append(f"REL_CUTOFF = {rel_cutoff:g} Ry is low; 50-70 Ry is the usual range.")

    multiplicity = int(settings.get("multiplicity", 1))
    if multiplicity > 1 and not settings.get("uks"):
        messages.append(
            f"MULTIPLICITY {multiplicity} needs an unrestricted calculation — UKS is written "
            "automatically here, but check that it is what you intended."
        )
    messages.extend(_spin_warnings(cell, settings))
    if int(settings.get("charge", 0)) != 0 and settings.get("periodic", "XYZ") != "NONE":
        messages.append(
            "A charged periodic cell is neutralised by a background charge; use &POISSON with "
            "PSOLVER MT for a genuinely isolated charged system."
        )

    if hf_fraction(settings) > 0.0:
        messages.append(
            f"{settings.get('functional')} is a hybrid: an &HF section is written with "
            f"FRACTION {hf_fraction(settings):g}, but check EPS_SCHWARZ and MAX_MEMORY for "
            "your machine, and expect it to cost far more than a GGA. An &AUXILIARY_DENSITY_"
            "MATRIX_METHOD (ADMM) basis makes it affordable."
        )
        if str(settings.get("periodic", "XYZ")).upper() != "NONE":
            radius = hf_cutoff_radius(cell)
            messages.append(
                f"The truncated Coulomb operator fits half the shortest face-to-face cell width, "
                f"so CUTOFF_RADIUS is {radius:.2f} A here. Below about 6 A the exchange is "
                "noticeably truncated — use a larger cell if you need the full hybrid."
            )
        if uses_kpoints:
            messages.append(
                "This generator uses direct HFX: select Gamma sampling. CP2K's k-point "
                "hybrids need an RI-HFX configuration."
            )

    if not is_ot and int(settings.get("added_mos", 0)) < 1:
        messages.append(
            "Smearing needs empty states — set ADDED_MOS to roughly 20% of the occupied orbitals."
        )
    return messages


def _cell_opt_warnings(cell: Cell, settings: Dict) -> List[str]:
    if _run_type(settings) != "CELL_OPT":
        return []
    periodic = _periodic(settings)
    if periodic == "NONE" or _is_boxed_molecule(cell):
        return [
            "CELL_OPT also relaxes the box around a molecule, which has no physical meaning and "
            "changes the vacuum. Use GEO_OPT."
        ]
    messages = []
    if len(periodic) == 2:
        messages.append(
            f"CP2K releases up to at least 2026.1 stop a CELL_OPT with PERIODIC {periodic} "
            "(\"Stress Tensor not tested for 2D systems\"). Use PERIODIC XYZ to relax a slab's cell."
        )
    if _keeps_vacuum(cell, settings):
        messages.append(
            f"CELL_OPT keeps the c vector (CONSTRAINT Z), because the cell has "
            f"{vacuum_gap(cell):.1f} A of empty space along c and is taken as a slab. Delete "
            "that line for a bulk crystal."
        )
    free = [axis for axis in _open_axes(cell) if axis < 2 and "XYZ"[axis] in periodic]
    if free:
        messages.append(
            f"The vacuum along {_axis_names(free)} is free to change in CELL_OPT and may "
            "collapse. Put it along c, which is then kept, or use GEO_OPT."
        )
    return messages


def _data_file_warnings(cell: Cell, settings: Dict) -> List[str]:
    """Elements CP2K's own data files have no basis set or potential for.

    Nothing is said about another file: only the user knows what it holds.
    """

    def _file(key):
        return str(settings.get(key, "")).replace("\\", "/").rsplit("/", 1)[-1].strip()

    def _missing(covered):
        return [
            element for element, _ in sorted_by_species(cell)[1]
            if element in SYMBOLS and element not in covered
        ]

    messages = []
    basis = settings.get("basis_set", BASIS_SETS[0])
    missing = _missing(_BASIS_ELEMENTS.get(basis, SYMBOLS))
    if missing and _file("basis_file") == "BASIS_MOLOPT":
        if set(missing) & _BASIS_ELEMENTS[BASIS_SETS[0]]:
            hint = f"{BASIS_SETS[0]} exists for H to Rn except La to Lu."
        else:
            hint = "No basis set offered here has them: edit &KIND and name a file that does."
        messages.append(
            f"BASIS_MOLOPT has no {basis} for {', '.join(missing)}, so CP2K will stop. {hint}"
        )
    potential = _POTENTIAL_BY_FUNCTIONAL.get(settings.get("functional", "PBE"), "GTH-PBE")
    missing = _missing(_POTENTIAL_ELEMENTS[potential])
    if missing and _file("potential_file") in ("GTH_POTENTIALS", "POTENTIAL"):
        if set(missing) & _H_TO_RN:
            hint = "GTH-PBE exists for H to Rn: use PBE, or write GTH-PBE for them in &KIND."
        else:
            hint = "No potential offered here has them."
        messages.append(
            f"{_file('potential_file')} has no {potential} for {', '.join(missing)}, so CP2K "
            f"will stop. {hint}"
        )
    return messages


def _spin_warnings(cell: Cell, settings: Dict) -> List[str]:
    messages = []
    multiplicity = int(settings.get("multiplicity", 1))
    unrestricted = bool(settings.get("uks")) or multiplicity > 1
    is_ot = _uses_ot(settings)
    electrons = _electrons(cell, settings)
    if electrons is not None:
        parity, needed = ("odd", "even") if electrons % 2 else ("even", "odd")
        if unrestricted and (electrons + multiplicity) % 2 == 0:
            messages.append(
                f"The number of electrons is {parity}, so MULTIPLICITY {multiplicity} is "
                f"impossible and CP2K will stop: it must be {needed}. Check CHARGE too."
            )
        elif not unrestricted and electrons % 2 and is_ot:
            messages.append(
                "The number of electrons is odd, so CP2K will stop without UKS. Set an even "
                "MULTIPLICITY (2 for one unpaired electron), choose the smearing solver for a "
                "metal, or check CHARGE."
            )
    if multiplicity > 1 and not is_ot:
        messages.append(
            f"With smearing, MULTIPLICITY {multiplicity} is only the start of the SCF and is not "
            f"kept. To keep it add FIXED_MAGNETIC_MOMENT {multiplicity - 1} to &SMEAR by hand."
        )
    magnetic = [e for e, _ in sorted_by_species(cell)[1] if e in _MAGNETIC]
    if settings.get("uks") and multiplicity == 1 and magnetic:
        messages.append(
            f"UKS with MULTIPLICITY 1 starts {', '.join(magnetic)} without a magnetic moment and "
            "will probably stay there. Set a multiplicity or add MAGNETIZATION to &KIND by hand."
        )
    return messages


def input_errors(cell: Cell, settings: Dict) -> List[str]:
    """Configurations this writer cannot turn into a runnable input."""
    errors = []
    for key, keyword in _POSITIVE_NUMBERS:
        if key == "max_force" and _run_type(settings) not in ("GEO_OPT", "CELL_OPT"):
            continue  # not written
        value = settings.get(key, 1.0)
        try:
            valid = 0.0 < parse_number(value) < math.inf
        except ValueError:
            valid = False
        if not valid:
            errors.append(f"{keyword} must be a positive number such as 1.0E-6, not '{value}'.")

    periodic = _periodic(settings)
    if len(periodic) == 1:
        if not _is_orthorhombic(cell):
            errors.append(
                f"CP2K stops for PERIODIC {periodic} unless the cell is orthorhombic, with a, b "
                "and c along x, y and z."
            )
        if _run_type(settings) == "CELL_OPT":
            errors.append(
                f"CP2K has no stress tensor for PERIODIC {periodic}, so CELL_OPT stops. Use "
                "GEO_OPT, or PERIODIC XYZ."
            )

    vdw = str(settings.get("vdw") or "None")
    if vdw != "None":
        functional = settings.get("functional", "PBE")
        if _VDW_REFERENCE.get(functional, "PBE") is None:
            errors.append(
                f"CP2K has no {vdw} parameters for {functional} and stops. Set Dispersion to "
                "None or choose another functional."
            )
        heavy = [e for e, _ in sorted_by_species(cell)[1] if (atomic_number(e) or 0) > 54]
        if vdw == "DFT-D2" and heavy:
            errors.append(
                f"DFT-D2 has no parameters beyond Xe ({', '.join(heavy)}). Use DFT-D3 instead."
            )
    if max(effective_mesh(cell, settings)) > 1 and hf_fraction(settings) > 0:
        errors.append("This generator's direct HFX setup requires Gamma sampling; k-point HFX needs an RI-HFX configuration.")
    if not str(settings.get("scf_solver", SCF_SOLVERS[0])).startswith("OT") and int(settings.get("added_mos", 20)) == 0:
        errors.append("Smearing requires nonzero ADDED_MOS.")
    return errors
