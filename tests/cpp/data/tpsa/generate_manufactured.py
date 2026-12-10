"""Generates tests/cpp/tpsa_manufactured.h: manufactured solutions of the elasticity
problem (1.14), (1.15) of Nordbotten and Keilegavlen, CAMWA 197 (2025) 259-294, with
the right-hand sides derived symbolically.

Solutions (zero displacement on the boundary of the unit square or cube):
  MS1: u of eq. (6.1) (in 2d u = (d_2 psi, -d_1 psi), psi = sin^2(pi x_1) sin^2(pi x_2)),
       r of eq. (6.1) (in 2d r = 100 x_1 (1 - x_1) sin(pi x_2)), p = 0.
  MS2: u and r of MS1, p = prod_i cos(pi x_i).
Both displacements are divergence free, so the source of the solid mass equation is
f^p = -p / lambda; the script checks div u = 0.
  HET: piecewise-constant shear modulus mu (any positive value per region, in particular
       1 and a contrast of 1e6 or 1e-6 between the regions), u = g / mu with
       g = phi (1, 1 + x_1) in 2d and g = phi (1, 1 + x_1, 1 + x_2) in 3d,
       phi = prod_i (x_i - 1/2) sin(pi x_i); g vanishes on the boundary of the unit square
       or cube and on the planes x_i = 1/2, where the regions meet. r and p are those of MS2.
       Then sigma = 2 mu grad u + S* r + p I = 2 grad g + S* r + p I in every region, with
       the interface conditions (continuity of u and of sigma N) satisfied since g = 0 on the
       interface planes and grad g, r, p are continuous. The right-hand sides divided by mu are
         f^u = div(2 grad g + S* r + p I)      (independent of mu),
         f^r = (div(S* g) - r) / mu,  f^p = div(g) / mu - p / lambda.
All solutions emit g (the displacement times mu; g = u for mu = 1), r, p and the mu-free
parts
  force_displacement = div(2 grad g + S* r + p I),
  force_rotation     = div(S* g) - r,
  div_displacement   = div g,
so that for a shear modulus mu in a region the test uses u = g / mu, f^u, f^r = force_rotation / mu
and f^p = div_displacement / mu - p / lambda.

The right-hand sides are
  f^u = div(2 mu grad u + S* r + p I),  f^r = div(S* u) - r / mu,
with (S* r)_{il} = -eps_{ilk} r_k in 3d, S* r = [[0, -r], [r, 0]] and S* u = (-u_2, u_1)
in 2d, and (div sigma)_i = sum_l d_l sigma_{il}. These conventions give the face
operators of the discretization (sigma N = 2 mu grad u N + r x N + p N, with R v = N x v).

Usage: python generate_manufactured.py <output header>
"""

import sys

import sympy as sp

PI = sp.pi


def levi_civita(i, j, k):
    return sp.LeviCivita(i, j, k)


def solution(nd, kind):
    """Returns (x, g, r, p) of MS1, MS2 or HET ('g' is u for MS1 and MS2)."""
    with_pressure = kind != "ms1"
    x = sp.symbols(f"x0:{nd}")
    if kind == "het":
        phi = sp.Integer(1)
        for xi in x:
            phi *= (xi - sp.Rational(1, 2)) * sp.sin(PI * xi)
        g = sp.Matrix([phi] + [phi * (1 + x[i]) for i in range(nd - 1)])
        _, _, r, p = solution(nd, "ms2")
        # The symbols of the recursive call are the same objects (same names).
        return x, g, r, p
    if nd == 2:
        psi = sp.sin(PI * x[0]) ** 2 * sp.sin(PI * x[1]) ** 2
        u = sp.Matrix([sp.diff(psi, x[1]), -sp.diff(psi, x[0])])
        r = sp.Matrix([100 * x[0] * (1 - x[0]) * sp.sin(PI * x[1])])
        pressure = sp.cos(PI * x[0]) * sp.cos(PI * x[1])
    else:
        phi = sp.sin(PI * x[0]) ** 2 * sp.sin(PI * x[1]) ** 2 * sp.sin(PI * x[2]) ** 2
        u = sp.Matrix(
            [
                sp.diff(phi, x[(i + 1) % 3]) - sp.diff(phi, x[(i - 1) % 3])
                for i in range(3)
            ]
        )
        r = sp.Matrix(
            [
                100
                * x[i]
                * (1 - x[i])
                * sp.sin(PI * x[(i + 1) % 3])
                * sp.sin(PI * x[(i - 1) % 3])
                for i in range(3)
            ]
        )
        pressure = sp.cos(PI * x[0]) * sp.cos(PI * x[1]) * sp.cos(PI * x[2])
    p = pressure if with_pressure else sp.Integer(0)
    return x, u, r, p


def rotation_matrix(nd, r):
    """S* r as an nd x nd matrix."""
    if nd == 2:
        return sp.Matrix([[0, -r[0]], [r[0], 0]])
    return sp.Matrix(
        3, 3, lambda i, l: -sum(levi_civita(i, l, k) * r[k] for k in range(3))
    )


def displacement_rotation(nd, u):
    """tau = S* u, as nd x 1 (2d) or nd x nd (3d)."""
    if nd == 2:
        return sp.Matrix([-u[1], u[0]])
    return rotation_matrix(3, u)


def check_het(nd, x, g):
    """Checks the claims in the module docstring for HET."""
    mu = sp.Symbol("mu", positive=True)
    u = g / mu
    assert sp.simplify(2 * mu * u.jacobian(x) - 2 * g.jacobian(x)) == sp.zeros(nd, nd)
    for i in range(nd):
        for value in (0, sp.Rational(1, 2), 1):
            assert all(sp.simplify(e.subs(x[i], value)) == 0 for e in g)


def forces(nd, x, u, r, p, divergence_free=True):
    sigma = 2 * u.jacobian(x) + rotation_matrix(nd, r) + p * sp.eye(nd)
    f_u = sp.Matrix(
        [sum(sp.diff(sigma[i, l], x[l]) for l in range(nd)) for i in range(nd)]
    )
    tau = displacement_rotation(nd, u)
    if nd == 2:
        div_tau = sp.Matrix([sp.diff(tau[0], x[0]) + sp.diff(tau[1], x[1])])
    else:
        div_tau = sp.Matrix(
            [sum(sp.diff(tau[i, l], x[l]) for l in range(3)) for i in range(3)]
        )
    f_r = div_tau - r
    div_u = sum(sp.diff(u[i], x[i]) for i in range(nd))
    if divergence_free:
        assert sp.simplify(div_u) == 0
    return (
        [sp.simplify(e) for e in f_u],
        [sp.simplify(e) for e in f_r],
        sp.simplify(div_u),
    )


def emit(name, nd, components):
    lines = [f"inline void {name}(const double* x, double* out)", "{"]
    for k, expr in enumerate(components):
        lines.append(f"    out[{k}] = {sp.cxxcode(expr, standard='c++17')};")
    lines.append("}")
    return "\n".join(lines)


def main(path):
    out = [
        "// Generated by data/tpsa/generate_manufactured.py; do not edit. Manufactured solutions of",
        "// the elasticity problem (1.14), (1.15) of Nordbotten and Keilegavlen, CAMWA 197 (2025),",
        "// on the unit square (nd = 2) and cube (nd = 3). See the script for the definitions of",
        "// MS1 (p = 0), MS2 (p != 0) and HET (piecewise-constant mu) and of the right-hand sides.",
        "// The `displacement` is u times mu (u for MS1 and MS2, where mu = 1); the forces and",
        "// `div_displacement` are the mu-free parts described in the script. In every function x",
        "// holds the nd coordinates and `out` receives the nd (displacement, force_displacement) or",
        "// nr (rotation, force_rotation) components, or one (pressure, div_displacement).",
        "#pragma once",
        "",
        "#include <cmath>",
        "",
        "namespace tpsa_manufactured",
        "{",
        "// clang-format off",
    ]
    for nd in (2, 3):
        for ms in ("ms1", "ms2", "het"):
            x, u, r, p = solution(nd, ms)
            if ms == "het":
                check_het(nd, x, u)
            f_u, f_r, div_u = forces(nd, x, u, r, p, divergence_free=ms != "het")
            tag = f"{ms}_{nd}d"
            subs = {x[i]: sp.Symbol(f"x[{i}]") for i in range(nd)}

            def sub(exprs, subs=subs):
                return [e.subs(subs, simultaneous=True) for e in exprs]

            out += [
                emit(f"{tag}_displacement", nd, sub(list(u))),
                emit(f"{tag}_rotation", nd, sub(list(r))),
                emit(f"{tag}_pressure", nd, sub([p])),
                emit(f"{tag}_force_displacement", nd, sub(f_u)),
                emit(f"{tag}_force_rotation", nd, sub(f_r)),
                emit(f"{tag}_div_displacement", nd, sub([div_u])),
                "",
            ]
    out.append("// clang-format on")
    out.append("}  // namespace tpsa_manufactured")
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
