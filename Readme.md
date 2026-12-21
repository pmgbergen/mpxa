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

## Poromechanics and thermo-poromechanics with mpxa
PorePy's models with `TpsaPoromechanicsMixin` (four fields: displacement, rotation stress,
total pressure, fluid pressure) run with mpxa's discretizations and give the solution of the
pure Python run to round-off: `mpxa.TpsaAd` for the momentum balance and `mpxa.TpfaAd` or
`mpxa.MpfaAd` for the Darcy flux (and the Fourier flux in thermo-poromechanics).

    class Model(
        mpxa.MpxaFluxDiscretizationMixin,
        pp.poromechanics.TpsaPoromechanicsMixin,
        pp.Poromechanics,
    ):
        def stress_discretization(self, subdomains):
            return mpxa.TpsaAd(self.stress_keyword, subdomains, self.nd)

        def darcy_flux_discretization(self, subdomains):
            return mpxa.MpfaAd(self.darcy_keyword, subdomains, self.nd)

For `pp.Thermoporomechanics`, also override `fourier_flux_discretization`.

* `mpxa.MpxaFluxDiscretizationMixin` is needed, and goes first among the bases. PorePy's
  models accept only `pp.Tpfa` and `pp.Mpfa` themselves as fluxes that are re-discretized in
  every non-linear iteration, and reject subclasses such as `mpxa.Tpfa`.
* `mpxa.Tpfa` and `mpxa.Mpfa` derive from `pp.Tpfa` and `pp.Mpfa`, and the Ad wrappers from
  PorePy's, so PorePy's tests for the type (circumcentres on simplex grids, `DarcysLawAd`)
  treat them as PorePy's own. Partial updates of `pp.Mpfa` (`update_discretization`,
  `specified_cells`, `specified_faces`, `specified_nodes`) and `reconstruct_on_internal_faces`
  raise `NotImplementedError`; Robin conditions for the flux raise `RuntimeError`; a tensor
  with the wrong number of cells raises `ValueError`. `mpfa_eta` must be absent, `None` or
  PorePy's default for the grid (`determine_eta`: 1/3 on simplex grids, 0 on others),
  otherwise `NotImplementedError` is raised. mpxa places the continuity points from the cell
  topology (simplex cells: 1/3), PorePy from the grid name; they agree on the Cartesian,
  structured simplex and gmsh simplex grids that PorePy builds. They differ on grids that
  PorePy extrudes from a simplex grid (`extrude_grid`): the name stays that of the simplex
  grid, so PorePy's default is 1/3, while the cells are prisms and mpxa uses 0. To
  compare with `pp.Mpfa` there, set `mpfa_eta` to 0 for `pp.Mpfa` only; `mpxa.Mpfa` takes
  no `mpfa_eta` other than the default of the name. On 1d grids the name gives 0 and the
  topology 1/3, which does not change the flux.
* **Thermal stress.** PorePy's TPSA model for thermo-poromechanics has no thermal stress:
  the temperature does not load the solid, so a heated body does not expand. mpxa reproduces
  this, and `mpxa.Tpsa.discretize` emits `mpxa.TpsaCouplingIgnoredWarning` when the
  parameters hold a non-zero coupling to a scalar variable other than the fluid pressure
  (it is silent for poromechanics and for a thermal expansion of zero). Silence it with
  `warnings.filterwarnings("ignore", category=mpxa.TpsaCouplingIgnoredWarning)` once the
  model is understood. Use MPSA models if the thermal stress matters.
* **Grids.** TPSA is consistent only on grids whose faces are orthogonal to the vectors
  between cell centres (tpsa.pdf, section 5), such as Cartesian grids. On gmsh simplex
  grids the rotation and the total pressure of the coupled model do not converge, in PorePy
  and mpxa alike; moving the cell centres to circumcentres improves the errors but does not
  restore convergence in the cases tried. TPFA has the same condition.
* The tests are `tests/python/porepy/test_tpsa_biot_*.py`: model comparisons with PorePy
  (2d, 3d, fractures that open and close, intersecting fractures, Robin conditions, simplex
  grids with circumcentres, thermo-poromechanics) and the convergence of the four-field
  model for a manufactured solution with mixed conditions.

# Licence
See [Licence](https://github.com/keileg/mpxa/blob/main/LICENSE).

# Installation
`pip install .` or `pip install -e .` builds the c++ library and makes it accessible
from python. Use `pip uninstall mpxa` and install again to rebuild the c++ library.
