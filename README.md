# MoleditPy CP2K Input Generator

[![Python CI](https://github.com/HiroYokoyama/moleditpy_cp2k_input_generator/actions/workflows/test.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_cp2k_input_generator/actions/workflows/test.yml)
![Test Coverage](https://img.shields.io/badge/coverage->90%25-green)
[![GitHub tag](https://img.shields.io/github/v/tag/HiroYokoyama/moleditpy_cp2k_input_generator?label=version)](https://github.com/HiroYokoyama/moleditpy_cp2k_input_generator/tags)
[![GitHub Downloads](https://img.shields.io/github/downloads/HiroYokoyama/moleditpy_cp2k_input_generator/total)](https://github.com/HiroYokoyama/moleditpy_cp2k_input_generator/releases)

A [MoleditPy](https://github.com/HiroYokoyama/python_molecular_editor) plugin that
writes **CP2K (Quickstep)** input files from a molecule or a crystal structure,
with a live preview of the complete input before you save.

## What it does

- **Three structure sources**
  - the molecule currently open in MoleditPy, wrapped in an orthorhombic vacuum box
  - a `.cif` file loaded from disk (asymmetric unit expanded with the CIF's own
    symmetry operations)
  - the structure already open in the **CIF Viewer** plugin panel, copied across
    without re-reading the file
- **Supercells** — independent a/b/c repeats applied to any source
- **Vacuum per axis** — pad one axis only (the usual slab setup) instead of a
  uniform box
- Slabs are built by the separate [Slab Builder](https://github.com/HiroYokoyama/moleditpy_slab_builder) plugin,
  which writes a CIF this plugin reads back
- **Run types** — `ENERGY_FORCE`, `GEO_OPT`, `CELL_OPT` and `MD`, with `&MOTION`
  written only when the run type needs it. `CELL_OPT` keeps the c vector of a slab
  (`CONSTRAINT Z`), so that its vacuum stays
- **&DFT** — MOLOPT basis sets and matching GTH potentials per `&KIND`, charge and
  multiplicity (UKS forced when needed), `&MGRID` cutoffs, `&QS EPS_DEFAULT`,
  XC functional (PBE / BLYP / BP / PADE / PBE0 / B3LYP) and DFT-D2/D3/D3(BJ)
  dispersion via `&PAIR_POTENTIAL` (not with PADE; D2 up to Xe only)
- **Two SCF strategies** — `&OT` with `&OUTER_SCF` for insulators and molecules,
  or diagonalisation with Fermi-Dirac `&SMEAR`, `ADDED_MOS` and Broyden mixing for
  metals (OT cannot handle fractional occupations)
- **&KPOINTS** — Gamma-only (section omitted), a Monkhorst-Pack mesh, or a mesh
  derived from a target reciprocal-space spacing. On a hexagonal or primitive fcc
  lattice the automatic mesh is raised to odd divisions, because CP2K shifts an even
  Monkhorst-Pack mesh off Gamma, which breaks the symmetry there. One k-point is
  written along a direction that is not periodic, and along the vacuum of a slab
  (a check box turns the latter off)
- **&SUBSYS** — `&CELL` vectors with configurable `PERIODIC`, `&COORD` as scaled or
  cartesian coordinates, and one `&KIND` per element

The `&KIND` potential follows the functional (`GTH-PBE`, `GTH-BLYP`, `GTH-BP`, `GTH-PADE`).
These are the functional aliases from `GTH_POTENTIALS`, which resolve to the right
valence without per-element `-qN` guessing. Not every set exists for every element, and
the dialog warns when CP2K's own data files lack one:

| Set | Elements |
|---|---|
| `DZVP-MOLOPT-SR-GTH`, `SZV-MOLOPT-SR-GTH` | H to Rn except La to Lu |
| `DZVP-`, `TZVP-`, `TZV2P-MOLOPT-GTH` | H C N O F Si P S Cl |
| `GTH-PBE`, `GTH-PADE` | H to Rn |
| `GTH-BLYP` | H to Kr, Sr Y Zr Mo Ru Rh Pd Ag In Sb Te I Ba Ce Gd W Au Bi |
| `GTH-BP` | H to Kr, Zr Ru Te Cs |

- **Checks** — a warning strip flags the classic mistakes: a molecule sampled
  with a k-mesh, k-points across a slab's vacuum, k-points with the OT solver, an even
  mesh on a hexagonal lattice, a crystal cut by `PERIODIC`, cut-offs that are too low,
  a charge or multiplicity that does not fit the electrons or the molecule, and charged
  cells. Settings that CP2K cannot run at all disable *Save*

- **Charge and multiplicity** can be read straight from the molecule, for every copy of
  it in a supercell (unpaired electrons of the copies are taken as parallel)

## Install

Plugin Manager → install from the MoleditPy plugin registry, or drop the
`cp2k_input_generator` folder into your MoleditPy plugins directory.

Requires `numpy` (already a MoleditPy dependency). `pymatgen` is optional and is
used only to expand a CIF Viewer structure that holds nothing but the asymmetric
unit; reading a `.cif` file directly never needs it.

## Use

**File → Export → CP2K Input (Quickstep)...**

Pick a structure source on the *Structure* tab, set the run up on *DFT*, *SCF* and
*Motion*, check the *Preview* tab, then **Save Input...**.

## Shared modules

`cell_model.py`, `elements.py`, `cell_preview.py` and `structure_panel.py` are
owned by
[`moleditpy-periodic-shared`](https://github.com/HiroYokoyama/moleditpy-periodic-shared)
and vendored into each plugin via a `_periodic_shared` git submodule. They are
**not committed directly** — `scripts/materialize_shared.py` copies them into
the package directory at test/build time. To pick up upstream changes:

```bash
cd _periodic_shared && git pull origin main && cd ..
git add _periodic_shared && git commit -m "chore: pull latest moleditpy-periodic-shared"
python scripts/materialize_shared.py
```

The CIF reader, lattice construction and symmetry de-duplication are derived from
the [MoleditPy CIF Viewer](https://github.com/HiroYokoyama/moleditpy_cif_viewer)
plugin's parser.

## Tests

```bash
python -m pytest tests/ -v
```

## Licence

GNU Lesser General Public License v3.0 — see [LICENSE](LICENSE).

## Licensing scope

First-party code in this migration is LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING) and [dependency/provenance terms](LICENSING.md). Third-party components and historical releases retain their own terms.
