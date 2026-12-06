"""Time the C++ TPFA and MPFA discretizations as called from Python.

Each case measures the Python call `mpxa.Tpfa.discretize` or `mpxa.Mpfa.discretize`
with the arguments PorePy passes (grid, data dictionary with a tensor and boundary
conditions). The time therefore covers the Python bindings: the conversion of grid,
tensor and boundary conditions, the C++ computation and the return of the matrices.
It is not the C++ computation alone.

Usage:
    python bench_case.py CASE_NAME    # print the timings of one case as JSON
    python bench_case.py --list       # print all case names
    python bench_case.py mpfa_2d_medium_setup

Case names are `<method>_<grid>_<size>_<phase>`, see CASES. Each case runs in its
own process and prints one JSON object with the times (seconds) of each timed call
and the peak resident memory (MB) that the case adds on top of the process after
imports.

- `setup`: the first `discretize` call on a grid, in a fresh data dictionary,
  after one untimed warm-up call on a small grid.
- `rediscretize`: repeated `discretize` calls on the same data dictionary with a
  new tensor each time, after one untimed warm-up call.
- Size `medium` is the only size defined: grids with 10^4 cells in 2d and 3 000 to
  8 000 cells in 3d, for which one call takes 0.1 to 0.2 s.
"""

import json
import resource
import sys

import numpy as np
import porepy as pp

import mpxa

NUM_TIMED = 7
KEY = "flow"

# name: (method, grid factory, phase)
CASES = {
    "tpfa_2d_medium_setup": ("tpfa", lambda: pp.CartGrid([100, 100]), "setup"),
    "tpfa_2d_medium_rediscretize": (
        "tpfa",
        lambda: pp.CartGrid([100, 100]),
        "rediscretize",
    ),
    "tpfa_3d_medium_setup": ("tpfa", lambda: pp.CartGrid([20, 20, 20]), "setup"),
    "tpfa_3d_medium_rediscretize": (
        "tpfa",
        lambda: pp.CartGrid([20, 20, 20]),
        "rediscretize",
    ),
    "mpfa_2d_medium_setup": ("mpfa", lambda: pp.CartGrid([100, 100]), "setup"),
    "mpfa_2d_medium_rediscretize": (
        "mpfa",
        lambda: pp.CartGrid([100, 100]),
        "rediscretize",
    ),
    "mpfa_3d_medium_setup": ("mpfa", lambda: pp.CartGrid([15, 15, 15]), "setup"),
    "mpfa_3d_medium_rediscretize": (
        "mpfa",
        lambda: pp.CartGrid([15, 15, 15]),
        "rediscretize",
    ),
    "mpfa_3d_simplex_medium_setup": (
        "mpfa",
        lambda: pp.StructuredTetrahedralGrid([8, 8, 8]),
        "setup",
    ),
}


def peak_mb() -> float:
    # ru_maxrss is in kB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def make_tensor(g: pp.Grid, seed: int) -> pp.SecondOrderTensor:
    """Full, cell-wise varying tensor (SPD for the diagonal dominance below)."""
    rng = np.random.default_rng(seed)
    n = g.num_cells
    d = [1 + rng.random(n) for _ in range(3)]
    off = [0.1 * rng.random(n) for _ in range(3)]
    if g.dim == 2:
        return pp.SecondOrderTensor(d[0], d[1], 1.0, off[0], 0.0, 0.0)
    return pp.SecondOrderTensor(d[0], d[1], d[2], off[0], off[1], off[2])


def make_data(g: pp.Grid, seed: int) -> dict:
    bc = pp.BoundaryCondition(g)
    faces = g.get_all_boundary_faces()
    bc.is_dir[faces[::2]] = True
    bc.is_neu[faces[::2]] = False
    return {
        pp.PARAMETERS: {
            KEY: {
                "second_order_tensor": make_tensor(g, seed),
                "bc": bc,
                "ambient_dimension": g.dim,
            }
        },
        pp.DISCRETIZATION_MATRICES: {KEY: {}},
    }


def new_discr(method: str):
    return mpxa.Tpfa(KEY) if method == "tpfa" else mpxa.Mpfa(KEY)


def main(name: str) -> None:
    import time

    baseline = peak_mb()  # after imports; the grid and warm-up count as the case's
    method, factory, phase = CASES[name]
    # Warm-up on a small grid: loads libraries, touches the code paths.
    small = pp.CartGrid([3] * factory().dim)
    small.compute_geometry()
    new_discr(method).discretize(small, make_data(small, 0))

    g = factory()
    g.compute_geometry()
    times = []
    if phase == "setup":
        for i in range(NUM_TIMED):
            # A fresh discretization object and data each time: the first call.
            data = make_data(g, i)
            discr = new_discr(method)
            t0 = time.perf_counter()
            discr.discretize(g, data)
            times.append(time.perf_counter() - t0)
    else:
        discr = new_discr(method)
        data = make_data(g, 0)
        discr.discretize(g, data)  # untimed first call
        for i in range(NUM_TIMED):
            data[pp.PARAMETERS][KEY]["second_order_tensor"] = make_tensor(g, i + 1)
            t0 = time.perf_counter()
            discr.discretize(g, data)
            times.append(time.perf_counter() - t0)
    print(json.dumps({"name": name, "times": times, "peak_mb": peak_mb() - baseline}))


if __name__ == "__main__":
    if sys.argv[1] == "--list":
        print(" ".join(CASES))
    else:
        main(sys.argv[1])
