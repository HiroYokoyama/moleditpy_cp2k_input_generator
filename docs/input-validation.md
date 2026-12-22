# Input audit — 0.9.0 (2026-10-12)

Official references:

- [Poisson solvers](https://manual.cp2k.org/trunk/CP2K_INPUT/FORCE_EVAL/DFT/POISSON.html)
- [Hybrid k-point calculations](https://manual.cp2k.org/cp2k-2025_1-branch/methods/dft/hartree-fock/ri_kpoints.html)
- [Hybrid interaction potential](https://manual.cp2k.org/trunk/CP2K_INPUT/FORCE_EVAL/DFT/XC/HF/INTERACTION_POTENTIAL.html)
- [Dispersion parameters](https://manual.cp2k.org/trunk/CP2K_INPUT/FORCE_EVAL/DFT/XC/VDW_POTENTIAL/PAIR_POTENTIAL.html)

Partial periodicities now write matching electrostatic boundary conditions:
MT for NONE/XY, ANALYTIC for the other 1D/2D choices. ANALYTIC has slow
convergence, so vacuum/grid convergence remains a calculation requirement.
For the 1D choices (X, Y, Z) the ANALYTIC kernel equals the 3D periodic one for every
component without variation along the wire, so the images across the vacuum are not
decoupled; the dialog says so.
Hybrid cutoff radii round down to stay inside the inscribed cell sphere.
Numeric settings retain precision. D2 does not request the D3 parameter file.

The writer rejects direct HFX with a k-point mesh; CP2K supports such calculations
through RI-HFX, which this generator does not configure. Smeared diagonalisation
with zero added orbitals is rejected. Preview and save show these errors without
writing invalid input, and recover when corrected. Imports in the plugin entry
point, dialog and writer are at module scope.

Added after 0.14.1, read from the CP2K source (7.1.0 to 2026.1):

- `CELL_OPT` writes `STRESS_TENSOR ANALYTICAL`, without which it stops. `CONSTRAINT Z`
  is written for a slab: it fixes the whole c vector in CP2K's canonical frame (a along
  x, b in the xy plane), so it also holds for a tilted c.
- The stress tensor stops for `PERIODIC XY`, `XZ`, `YZ` (up to 2026.1, warning) and for
  `X`, `Y`, `Z` (every version, input error).
- `PERIODIC X`, `Y`, `Z` need an orthorhombic cell (input error).
- OT with k-points stops up to 2026.1 (warning).
- An even Monkhorst-Pack mesh is shifted off Gamma. On a lattice with a 60 or 120 degree
  angle the automatic mesh is raised to odd divisions; a typed even mesh gives a warning.
- The D2/D3 tables know BP as `BP86` and have no entry for PADE; D2 ends at Xe.
- Basis sets and potentials are compared with `BASIS_MOLOPT` and `GTH_POTENTIALS`.
- Odd or even electron counts are compared with MULTIPLICITY and UKS.

Tests cover section structure, all periodicities, numerical precision, cutoff
safety, and Qt preview/save recovery. No CP2K executable is installed here;
documentation and regression checks do not replace an engine calculation.
