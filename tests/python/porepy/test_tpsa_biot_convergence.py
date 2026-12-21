"""Convergence of mpxa's TPSA and TPFA/MPFA in PorePy's four-field poromechanics model,
for a manufactured Biot solution with different condition types on different sides and
non-zero boundary data.

The problem is that of tpsa.pdf, eqs. (1.2a)-(1.2d) with the constitutive law (1.3a) and
the change of variables (1.7), (1.8), on the unit square and cube:

    -div(sigma) = f_u,           sigma = 2 mu eps(u) + p_s I,
    div(u) - (p_s + alpha w) / lambda = 0,
    (1.2b): r = 2 mu r_0 with grad(u) + S* r_0 symmetric (no source),
    d/dt(phi) + div(q) = f_w,    q = -K grad(w), phi = phi_0 + n_inv w + alpha div(u),

with the total pressure p_s = lambda div(u) - alpha w (eq. (1.10), theta = alpha) and
the porosity of PorePy's model (see below). Conventions: (S* r)_il = -eps_ilk r_k in 3d
and S* r = [[0, -r], [r, 0]] in 2d, so r = -mu curl(u) (3d) and
r = mu (d_y u_x - d_x u_y) (2d).

The exact displacement and fluid pressure are smooth, linear in time and non-zero on
the boundary, except that the displacement vanishes on the west side (where it is
prescribed) and the fluid pressure on the north side (where it is prescribed), so that
one side of each physics has homogeneous data. The rotation r and total pressure p_s
follow from them. One implicit Euler step of length one is taken from the exact initial
state, which is zero. The body force and the fluid source are the exact ones, with the
storage term the exact difference quotient of the porosity, so that there is no time
error. The density is constant (zero fluid compressibility), there is no gravity, and
mu, lambda, alpha and the permeability tensor are constants. The setup follows PorePy's
poromechanics verification setups (tests/functional/setups/manu_poromech_nofrac_*.py).

Condition types differ between sides, and so between the physics at the corners:

- mechanics: displacement on the west side; traction on the east and north (and top)
  sides; rollers (displacement normal to the side, traction in the tangential
  directions) on the south side (and, in 3d, the bottom side);
- flow: pressure on the west and north sides; flux on the east and south (and bottom and
  top) sides.

The discrete L2 errors of u, r, p_s and w at the cell centres, relative to the norm of
the exact field, are computed on Cartesian grids. Rates are those of the two finest
grids. tpsa.pdf, section 6 (eq. (6.4) and the text after it), reports second order for
the displacement and first order for the rotation and the total pressure (the latter
with a margin in the bounds below). The fluid pressure is discretized by TPFA (diagonal
permeability, on which it is consistent on Cartesian grids) or MPFA (full permeability).
At the coarsest level the solution equals that of the model run with PorePy's own
discretizations.

The tests are marked slow: the finest grids are too large for an unoptimised build.
"""

import numpy as np
import porepy as pp
import pytest
import sympy as sym
from model_test_utils import assert_models_equal
from porepy.applications.md_grids.model_geometries import (
    CubeDomainOrthogonalFractures,
    SquareDomainOrthogonalFractures,
)
from porepy.models.poromechanics import Poromechanics, TpsaPoromechanicsMixin

import mpxa

pytestmark = pytest.mark.slow

MU, LAMBDA, ALPHA, PHI0 = 1.0, 1.0, 0.8, 0.3
# The permeability tensor of the flow, full for MPFA and its diagonal for TPFA.
PERMEABILITY = np.array([[1.0, 0.3, 0.2], [0.3, 1.5, -0.25], [0.2, -0.25, 2.0]])
# The inverse of the pore-space storage, as in PoroMechanicsPorosity: bulk modulus
# lambda + 2 mu / 3.
N_INV = (ALPHA - PHI0) * (1 - ALPHA) / (LAMBDA + 2 * MU / 3)


class ManufacturedSolution:
    """The exact fields at t = 1, as functions of the coordinates, evaluated at arrays
    of points (nd x n)."""

    def __init__(self, nd: int, permeability: np.ndarray):
        self.nd = nd
        x = sym.symbols("x0 x1 x2")[:nd]
        k = permeability[:nd, :nd]

        def trig(i: int, j: int):
            return sym.sin(sym.pi * x[j] + 0.3 + 0.4 * i + 0.2 * j)

        # Zero on the west side.
        u = [
            0.1 * x[0] * (1 + 0.3 * i) * sym.prod([trig(i, j) for j in range(nd)])
            for i in range(nd)
        ]
        # Zero on the north side.
        w = (1 - x[1]) * (1 + 0.5 * sym.prod([trig(3, j) for j in range(nd)]))

        grad_u = sym.Matrix(nd, nd, lambda i, j: sym.diff(u[i], x[j]))
        div_u = grad_u.trace()
        p_s = LAMBDA * div_u - ALPHA * w
        sigma = MU * (grad_u + grad_u.T) + p_s * sym.eye(nd)
        q = -k * sym.Matrix([sym.diff(w, xi) for xi in x])
        if nd == 2:
            r = [MU * (grad_u[0, 1] - grad_u[1, 0])]
        else:
            r = [
                -MU
                * (grad_u[(i + 2) % 3, (i + 1) % 3] - grad_u[(i + 1) % 3, (i + 2) % 3])
                for i in range(3)
            ]
        div_sigma = [
            sum(sym.diff(sigma[i, j], x[j]) for j in range(nd)) for i in range(nd)
        ]
        div_q = sum(sym.diff(q[i], x[i]) for i in range(nd))

        def fun(expr):
            f = sym.lambdify(x, expr, "numpy")
            return lambda pts: (
                np.asarray(f(*pts[:nd]), dtype=float) * np.ones(pts.shape[1])
            )

        self.u = [fun(e) for e in u]
        self.r = [fun(e) for e in r]
        self.p_s = fun(p_s)
        self.w = fun(w)
        self.sigma = [[fun(sigma[i, j]) for j in range(nd)] for i in range(nd)]
        self.q = [fun(e) for e in q]
        # Body force and the fluid source over the time step (the porosity change
        # is that from the zero initial state).
        self.body_force = [fun(-e) for e in div_sigma]
        self.fluid_source = fun(N_INV * w + ALPHA * div_u + div_q)


def _vector(fields, pts: np.ndarray) -> np.ndarray:
    """Components stacked per point (the layout of vector cell values in PorePy)."""
    return np.stack([f(pts) for f in fields], axis=0).ravel("F")


def _boundary_faces(bg: pp.BoundaryGrid) -> tuple[pp.Grid, np.ndarray]:
    sd = bg._parent
    return sd, np.where(sd.tags["domain_boundary_faces"])[0]


def _outward_normals(sd: pp.Grid, faces: np.ndarray) -> np.ndarray:
    """Outward face normals (nd x n), scaled by the face areas."""
    sign = np.asarray(sd.cell_faces.sum(axis=1)).ravel()[faces]
    return sd.face_normals[: sd.dim, faces] * sign


class BiotBoundaryAndSources(pp.PorePyModel):
    """Boundary conditions, permeability, material parameters and sources of the
    manufactured problem. ``params["permeability"]`` is the tensor, and
    ``params["exact"]`` the exact solution."""

    @property
    def exact(self) -> ManufacturedSolution:
        return self.params["exact"]

    def bc_type_mechanics(self, sd: pp.Grid) -> pp.BoundaryConditionVectorial:
        sides = self.domain_boundary_sides(sd)
        bc = pp.BoundaryConditionVectorial(sd, sides.all_bf, "neu")
        bc.is_dir[:, sides.west] = True
        bc.is_neu[:, sides.west] = False
        # Rollers: the normal component is a displacement, the tangential ones are
        # tractions.
        for side, normal in [(sides.south, 1), (sides.bottom, 2)]:
            if normal < self.nd:
                bc.is_dir[normal, side] = True
                bc.is_neu[normal, side] = False
        return bc

    def bc_type_darcy_flux(self, sd: pp.Grid) -> pp.BoundaryCondition:
        sides = self.domain_boundary_sides(sd)
        return pp.BoundaryCondition(sd, sides.west + sides.north, "dir")

    def bc_type_fluid_flux(self, sd: pp.Grid) -> pp.BoundaryCondition:
        return self.bc_type_darcy_flux(sd)

    def bc_values_displacement(self, bg: pp.BoundaryGrid) -> np.ndarray:
        # The values are used where the type is Dirichlet and the time is positive.
        if self.time_manager.is_at_initial_time():
            return np.zeros(self.nd * bg.num_cells)
        return _vector(self.exact.u, bg.cell_centers)

    def bc_values_stress(self, bg: pp.BoundaryGrid) -> np.ndarray:
        """Traction through the faces, outward and integrated over the faces."""
        if self.time_manager.is_at_initial_time():
            return np.zeros(self.nd * bg.num_cells)
        sd, faces = _boundary_faces(bg)
        normal = _outward_normals(sd, faces)
        sigma = self.exact.sigma
        traction = [
            sum(sigma[i][j](bg.cell_centers) * normal[j] for j in range(self.nd))
            for i in range(self.nd)
        ]
        return np.stack(traction, axis=0).ravel("F")

    def bc_values_pressure(self, bg: pp.BoundaryGrid) -> np.ndarray:
        if self.time_manager.is_at_initial_time():
            return np.zeros(bg.num_cells)
        return self.exact.w(bg.cell_centers)

    def _outward_flux(self, bg: pp.BoundaryGrid) -> np.ndarray:
        if self.time_manager.is_at_initial_time():
            return np.zeros(bg.num_cells)
        sd, faces = _boundary_faces(bg)
        normal = _outward_normals(sd, faces)
        return sum(self.exact.q[i](bg.cell_centers) * normal[i] for i in range(self.nd))

    def bc_values_darcy_flux(self, bg: pp.BoundaryGrid) -> np.ndarray:
        # The datum is the flux out of the domain, -K grad(w) . n (the sign of the flux,
        # as for the TPFA and MPFA matrices), integrated over the face.
        return self._outward_flux(bg)

    def bc_values_fluid_flux(self, bg: pp.BoundaryGrid) -> np.ndarray:
        return self._outward_flux(bg)

    def permeability(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        size = sum(sd.num_cells for sd in subdomains)
        values = np.tile(self.params["permeability"].ravel(), size)
        return pp.wrap_as_dense_ad_array(
            values, size=9 * size, name="permeability", grids=subdomains
        )

    def body_force(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        sd = subdomains[0]
        values = _vector(self.exact.body_force, sd.cell_centers) * np.repeat(
            sd.cell_volumes, self.nd
        )
        space = pp.ad.OperatorSpace.from_domains(
            subdomains, {pp.ad.GridEntity.cells: self.nd}
        )
        return pp.ad.DenseArray(values, "body_force", source=space, target=space)

    def fluid_source(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        sd = subdomains[0]
        values = self.exact.fluid_source(sd.cell_centers) * sd.cell_volumes
        space = pp.ad.OperatorSpace.from_domains(subdomains)
        return pp.ad.DenseArray(values, "fluid_source", source=space, target=space)


GEOMETRY = {2: SquareDomainOrthogonalFractures, 3: CubeDomainOrthogonalFractures}


def _params(nd: int, n: int, flow: str) -> dict:
    permeability = PERMEABILITY if flow == "mpfa" else np.diag(np.diag(PERMEABILITY))
    # The 3 x 3 tensor of PorePy: the nd x nd block and zero coupling to the rest.
    embedded = np.eye(3)
    embedded[:nd, :nd] = permeability[:nd, :nd]
    return {
        "times_to_export": [],
        "material_constants": {
            "solid": pp.SolidConstants(
                shear_modulus=MU,
                lame_lambda=LAMBDA,
                biot_coefficient=ALPHA,
                permeability=1.0,
                porosity=PHI0,
            ),
            "fluid": pp.FluidComponent(compressibility=0.0, density=1.0, viscosity=1.0),
        },
        "meshing_arguments": {"cell_size": 1.0 / n},
        "fracture_indices": [],
        "permeability": embedded,
        "exact": ManufacturedSolution(nd, permeability),
    }


def _model_classes(nd: int, flow: str):
    """The model with PorePy's discretizations and with mpxa's."""
    pp_flow, mpxa_flow = {
        "tpfa": (pp.ad.TpfaAd, mpxa.TpfaAd),
        "mpfa": (pp.ad.MpfaAd, mpxa.MpfaAd),
    }[flow]
    geometry = GEOMETRY[nd]

    class Expected(
        BiotBoundaryAndSources, geometry, TpsaPoromechanicsMixin, Poromechanics
    ):
        def darcy_flux_discretization(self, subdomains):
            return pp_flow(self.darcy_keyword, subdomains, self.nd)

    class Tested(
        mpxa.MpxaFluxDiscretizationMixin,
        BiotBoundaryAndSources,
        geometry,
        TpsaPoromechanicsMixin,
        Poromechanics,
    ):
        def stress_discretization(self, subdomains):
            return mpxa.TpsaAd(self.stress_keyword, subdomains, self.nd)

        def darcy_flux_discretization(self, subdomains):
            return mpxa_flow(self.darcy_keyword, subdomains, self.nd)

    return Expected, Tested


def _solve(model_class, params) -> pp.Model:
    params = dict(params)
    params["time_manager"] = pp.TimeManager(
        schedule=[0, 1], dt_init=1, constant_dt=True
    )
    model = model_class(params)
    pp.run_time_dependent_model(model)
    return model


def _errors(model: pp.Model) -> dict[str, float]:
    """Relative discrete L2 errors at the cell centres, volume weighted."""
    sd = model.mdg.subdomains()[0]
    exact = model.exact
    pts = sd.cell_centers
    es = model.equation_system
    nr = model.rotation_dimension()
    volume = sd.cell_volumes

    def relative(approx: np.ndarray, expected: np.ndarray, per_cell: int) -> float:
        weight = np.repeat(volume, per_cell)
        return float(
            np.sqrt(
                np.sum(weight * (approx - expected) ** 2) / np.sum(weight * expected**2)
            )
        )

    return {
        "u": relative(
            es.evaluate(model.displacement([sd])), _vector(exact.u, pts), model.nd
        ),
        "r": relative(
            es.evaluate(model.rotation_stress([sd])), _vector(exact.r, pts), nr
        ),
        "p_s": relative(es.evaluate(model.total_pressure([sd])), exact.p_s(pts), 1),
        "w": relative(es.evaluate(model.pressure([sd])), exact.w(pts), 1),
    }


SIZES = {2: [8, 16, 32, 64], 3: [4, 8, 16]}
# Minimum rates of the two finest grids: those of the TPSA convergence tests (u, r,
# p_s), and second order of the fluid pressure with a margin.
MIN_RATES = {"u": 1.8, "r": 1.3, "p_s": 0.9, "w": 1.8}


@pytest.mark.parametrize("flow", ["tpfa", "mpfa"])
@pytest.mark.parametrize("nd", [2, 3])
def test_biot_convergence_rates(nd, flow):
    errors = []
    for n in SIZES[nd]:
        _, tested = _model_classes(nd, flow)
        errors.append(_errors(_solve(tested, _params(nd, n, flow))))
    for name in MIN_RATES:
        print(name, [f"{e[name]:.3e}" for e in errors])
    sizes = SIZES[nd]
    rates = {
        name: np.log(errors[-2][name] / errors[-1][name])
        / np.log(sizes[-1] / sizes[-2])
        for name in MIN_RATES
    }
    print(f"Biot {nd}d {flow}: " + ", ".join(f"{k} {v:.2f}" for k, v in rates.items()))
    for name, minimum in MIN_RATES.items():
        assert rates[name] >= minimum, (
            f"{name}: rate {rates[name]:.2f}, errors {errors}"
        )


@pytest.mark.parametrize("flow", ["tpfa", "mpfa"])
@pytest.mark.parametrize("nd", [2, 3])
def test_biot_matches_porepy_on_coarsest_grid(nd, flow):
    expected_class, tested_class = _model_classes(nd, flow)
    params = _params(nd, SIZES[nd][0], flow)
    expected = _solve(expected_class, params)
    tested = _solve(tested_class, params)
    assert isinstance(
        tested.stress_discretization(tested.mdg.subdomains()), mpxa.TpsaAd
    )
    # The solution is loaded: it is close to the non-trivial exact one, not to zero.
    assert _errors(tested)["u"] < 0.5
    assert_models_equal(expected, tested, scale_variables=("u", "pressure"))
