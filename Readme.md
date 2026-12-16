# Multipoint flux discretizations

This repository provides an implementation of the multipoint flux approximation method in 
2d and 3d.
The core implementation is in C++, with python bindings provided for a limited set of the
functionality.
The primary motivation is to provide accelerated discretizations for 
[PorePy](https://github.com/pmgbergen/porepy), with suitable wrappers under implementation.

The software provided here, both the C++ code and Python wrappers, should be considered
immature and be used with some caution.

# Getting started
Currently, the best (least bad) starting point for the software is likely the PorePy wrappers, see
[here](https://github.com/keileg/mpxa/tree/main/tests/python/porepy), in particular
the file `test_fv.py`.

# Two-point stress approximation (TPSA)
`mpxa.Tpsa` is a drop-in replacement for `pp.Tpsa` (PorePy's two-point stress approximation
for elasticity), and `mpxa.TpsaAd` for `pp.ad.TpsaAd`. They give the same matrices as PorePy
to round-off, computed in C++.

Direct use, with the data dictionary PorePy's `Tpsa` reads and writes:

    import mpxa
    discr = mpxa.Tpsa("mechanics")          # instead of pp.Tpsa("mechanics")
    discr.discretize(sd, data)              # sd: 2d or 3d grid with geometry computed
    stress = data[pp.DISCRETIZATION_MATRICES]["mechanics"][discr.stress_displacement_matrix_key]

The shear modulus is read from `data[pp.PARAMETERS][keyword]["fourth_order_tensor"].mu` and
the conditions from `["bc"]`, a `pp.BoundaryConditionVectorial` with Dirichlet, Neumann or Robin
per face and component. Ten `scipy.sparse.csr_matrix` are stored: `stress`, `stress_rotation`,
`stress_total_pressure`, `rotation_displacement`, `rotation_rotation`, `mass_displacement`,
`mass_total_pressure`, `bound_stress`, `bound_rotation_displacement`, `bound_mass_displacement`.
Discretizing again replaces the matrices; earlier ones stay valid. The output arrays are moved from
C++ to NumPy and wrapped by SciPy without copies.

In a PorePy model, override `stress_discretization`:

    class Model(TpsaMomentumBalanceMixin, MomentumBalance):
        def stress_discretization(self, subdomains):
            return mpxa.TpsaAd(self.stress_keyword, subdomains, self.nd)

Differences from `pp.Tpsa`:
* The four matrices that reconstruct the displacement trace on boundary faces
  (`bound_displacement_cell`, `bound_displacement_face`, `bound_displacement_rotation_cell`,
  `bound_displacement_solid_pressure_cell`) are not computed. PorePy models do not use them.
* Unsupported input raises `NotImplementedError` as in PorePy: a non-identity basis, a Robin weight
  that is not diagonal, Robin mixed with Dirichlet or Neumann on one face, and grids that are
  not 2d or 3d.
* A 2d grid must lie in a plane parallel to the xy plane, and is not rotated into it. A 2d grid
  with a face normal that has a z component raises `ValueError`: the stress and rotation entries
  use only the x and y components of the normals, and `pp.Tpsa` is wrong on tilted grids too
  (pmgbergen/porepy#1873).

Known limits of `pp.Tpsa`, reproduced so that the two agree (see the documentation of
`mpxa.Tpsa` and `include/discr.h`):
* 3d faces with different types in the two tangential components, and mixed conditions on faces
  not aligned with a coordinate axis, do not reproduce a linear displacement exactly
  (pmgbergen/porepy#1868, #1870).
* Robin conditions follow PorePy's own form; a constant displacement is not stress free
  (pmgbergen/porepy#1869).
* Pure Neumann problems are discretized without complaint; the singular system is the caller's
  concern.

The tests in `tests/python/porepy/` compare `mpxa.Tpsa` with the installed `pp.Tpsa` on many
grids and conditions (`test_tpsa.py`, `test_tpsa_edge_cases.py`), test the bridge
(`test_tpsa_bridge.py`) and solve PorePy's momentum balance model with both
(`test_tpsa_model_integration.py`).

# Licence
See [Licence](https://github.com/keileg/mpxa/blob/main/LICENSE).

# Installation
`pip install .` or `pip install -e .` builds the c++ library and makes it accessible
from python. Use `pip uninstall mpxa` and install again to rebuild the c++ library.
