from __future__ import annotations

from typing import Callable
import warnings

import scipy.sparse as sps
import numpy as np
import porepy as pp
from porepy.numerics.ad.ad_utils import MergedOperator, wrap_discretization
from porepy.numerics.fv import _fvutils

import mpxa
from mpxa import _mpxa

## Functions for pre-processing discretization data


def _extract_data_for_discretization(
    sd: pp.Grid, parameter_dictionary: dict
) -> tuple[
    _mpxa.Grid, _mpxa.SecondOrderTensor, _mpxa.BoundaryCondition, np.ndarray | None
]:
    K_pp = parameter_dictionary["second_order_tensor"].copy()
    bc_pp = parameter_dictionary["bc"]
    # Rotate the grid and permeability tensor.
    if sd.dim == 2:
        g_pp, K_pp, rot_info = _rotate_2d_grid_to_xy_plane(sd, K_pp)
    elif sd.dim == 1:
        g_pp, K_pp, rot_info = _rotate_1d_grid_to_x_axis(sd, K_pp)
    else:
        g_pp = sd
        rot_info = None

    K_cpp = mpxa.convert_tensor_to_mpxa(K_pp, g_pp.dim)
    bc_cpp = mpxa.convert_bc_to_mpxa(bc_pp)
    g_cpp = mpxa.convert_grid_to_mpxa(g_pp)

    return g_cpp, K_cpp, bc_cpp, rot_info


def _rotate_2d_grid_to_xy_plane(
    g: pp.Grid, k: pp.SecondOrderTensor
) -> tuple[pp.Grid, pp.SecondOrderTensor, tuple[np.ndarray, np.ndarray]]:
    # Rotate the grid into the xy plane and delete third dimension. First make a
    # copy to avoid alterations to the input grid
    g = g.copy()
    (
        cell_centers,
        face_normals,
        face_centers,
        R,
        dim,
        nodes,
    ) = pp.map_geometry.map_grid(g)

    for s, field in zip(
        ["cell_centers", "face_normals", "face_centers", "nodes"],
        [cell_centers, face_normals, face_centers, nodes],
    ):
        grid_field = getattr(g, s)
        grid_field[: g.dim] = field[: g.dim]
        grid_field[g.dim :] = 0
        setattr(g, s, grid_field)

    # Rotate the permeability tensor and delete last dimension
    k.values = np.tensordot(R.T, np.tensordot(R, k.values, (1, 0)), (0, 1))
    k.values = np.delete(k.values, (2), axis=0)
    k.values = np.delete(k.values, (2), axis=1)
    return g, k, (R, dim)


def _rotate_1d_grid_to_x_axis(
    g: pp.Grid, k: pp.SecondOrderTensor
) -> tuple[pp.Grid, pp.SecondOrderTensor, np.ndarray]:
    # Unit vector along the grid. This breaks if the grid is not a straight line.
    # Nodes may be duplicated (e.g., where a fracture is split at an intersection),
    # so use the node farthest from the first one rather than an arbitrary pair.
    g = g.copy()
    diff = g.nodes - g.nodes[:, [0]]
    v = diff[:, np.argmax(np.linalg.norm(diff, axis=0))]
    v /= np.linalg.norm(v)

    # Project the grid geometry onto the line defined by v, and delete the other
    # dimensions.
    for s in ["cell_centers", "face_normals", "face_centers", "nodes"]:
        grid_field = getattr(g, s)
        grid_field[0] = np.einsum("i,ij->j", v, grid_field)
        grid_field[1:] = 0
        setattr(g, s, grid_field)

    # Project the permeability tensor onto the line defined by v.
    k_principal = np.einsum("i,ijk,j->k", v, k.values, v)
    k.values = np.zeros((3, 3, g.num_cells))
    k.values[0, 0] = k_principal
    return g, k, v


## Functions for post-processing the discretization matrices.


def _store_discretization_matrices(
    sd: pp.Grid,
    data: dict,
    keyword: str,
    discr_cpp: _mpxa.Discretization,
    rot_info: np.ndarray | None,
) -> None:

    try:
        ambient_dim = data[pp.PARAMETERS][keyword]["ambient_dimension"]
    except KeyError as e:
        raise ValueError(
            "ambient_dimension must be provided in parameter dictionary for the "
            "C++ discretization"
        ) from e

    # Special treatment for vector source terms.
    vector_source, bound_pressure_vector_source = _extract_rotate_vector_source(
        sd, ambient_dim, discr_cpp, rot_info
    )
    data[pp.DISCRETIZATION_MATRICES][keyword] = {
        key: mpxa.convert_matrix_mpxa_to_scipy(value)
        for key, value in {
            "flux": discr_cpp.flux,
            "bound_flux": discr_cpp.bound_flux,
            "bound_pressure_face": discr_cpp.bound_pressure_face,
            "bound_pressure_cell": discr_cpp.bound_pressure_cell,
        }.items()
    } | {
        "vector_source": vector_source,
        "bound_pressure_vector_source": bound_pressure_vector_source,
    }


def _extract_rotate_vector_source(
    sd: pp.Grid,
    ambient_dim: int,
    discr_cpp: _mpxa.Discretization,
    rot_info: np.ndarray | None,
) -> tuple[sps.spmatrix, sps.spmatrix]:
    vector_source_cpp = discr_cpp.vector_source
    bound_pressure_vector_source_cpp = discr_cpp.bound_pressure_vector_source

    if sd.dim == 3 or sd.dim == 0:
        assert ambient_dim >= sd.dim, (
            "The ambient dimension cannot be smaller than the grid dimension."
        )
        # No need for dimension reduction or rotation.
        vector_source = mpxa.convert_vector_source_mpxa_to_scipy(
            vector_source_cpp, ambient_dim=ambient_dim
        )
        bound_pressure_vector_source = mpxa.convert_vector_source_mpxa_to_scipy(
            bound_pressure_vector_source_cpp, ambient_dim=ambient_dim
        )
    elif sd.dim == 2 and ambient_dim == 2:
        # The C++ code has discretized the vector source as if it is 3d. Use a
        # special conversion method which strips away the z-coordinate from
        # column space of the vector source matrix and its boundary terms.
        vector_source = mpxa.convert_vector_source_mpxa_to_scipy(
            vector_source_cpp, ambient_dim=ambient_dim
        )
        bound_pressure_vector_source = mpxa.convert_vector_source_mpxa_to_scipy(
            bound_pressure_vector_source_cpp, ambient_dim=ambient_dim
        )
    elif sd.dim == 2 and ambient_dim == 3:
        # The C++ discretization have the right number of columns, but they were
        # discretized in the xy-plane. The simplest option is to right-multiply
        # the discretizations with a rotation to that xy-plane, as is done in the
        # called function.
        vector_source, bound_pressure_vector_source = (
            _rotate_vector_source_from_xy_plane_to_original(
                sd,
                ambient_dim,
                vector_source_cpp,
                bound_pressure_vector_source_cpp,
                rot_info,
            )
        )
    else:
        # This is a 1d grid. When we introduce a 1d grid aligned with the y-axis
        # this will need an extension (possibly outsourcing to tpfa), but keep the
        # code for now, to make the tests formally pass.
        vector_source, bound_pressure_vector_source = (
            _rotate_vector_source_from_1d_to_original(
                sd,
                ambient_dim,
                vector_source_cpp,
                bound_pressure_vector_source_cpp,
                rot_info,
            )
        )
    return vector_source, bound_pressure_vector_source


def _rotate_vector_source_from_xy_plane_to_original(
    sd: pp.Grid,
    vector_source_dim: int,
    vector_source_glob: np.ndarray,
    bound_pressure_vector_source_glob: np.ndarray,
    rot_info,
) -> tuple[sps.spmatrix, sps.spmatrix]:
    # Zero out non-active dimensions.
    vector_source = mpxa.convert_vector_source_mpxa_to_scipy(
        vector_source_glob, ambient_dim=sd.dim
    )
    bound_pressure_vector_source = mpxa.convert_vector_source_mpxa_to_scipy(
        bound_pressure_vector_source_glob, ambient_dim=sd.dim
    )
    R, active_dim = rot_info

    # We need to pick out the parts of the rotation matrix that gives the
    # in-plane (relative to the grid) parts, and apply this to all cells in the
    # grid. The simplest way to do this is to expand R[dim] via sps.block_diags,
    # however this scales poorly with the number of blocks. Instead, use the
    # existing workaround to create a csr matrix based on R, and then pick out
    # the right parts of that one.
    full_rot_mat = pp.matrix_operations.csr_matrix_from_dense_blocks(
        # Replicate R with the right ordering of data elements
        np.tile(R.ravel(), (1, sd.num_cells)).ravel(),
        # size of the blocks - this will always be the dimension of the rotation
        # matrix, that is, 3 - due to the grid coordinates being 3d. If the
        # ambient dimension really is 2, this is adjusted below.
        3,
        # Number of blocks
        sd.num_cells,
    )
    # Get the right components of the rotation matrix.
    dim_expanded = np.where(active_dim)[0].reshape(
        (-1, 1)
    ) + vector_source_dim * np.array(np.arange(sd.num_cells))
    # Dump the irrelevant rows of the global rotation matrix.
    glob_R = full_rot_mat[dim_expanded.ravel("F")]
    # Append a mapping from the ambient dimension onto the plane of this grid
    vector_source *= glob_R
    bound_pressure_vector_source *= glob_R
    return vector_source, bound_pressure_vector_source


def _rotate_vector_source_from_1d_to_original(
    sd: pp.Grid,
    vector_source_dim: int,
    vector_source_glob: np.ndarray,
    bound_pressure_vector_source_glob: np.ndarray,
    rot_info: np.ndarray,
) -> tuple[sps.spmatrix, sps.spmatrix]:
    vector_source = mpxa.convert_vector_source_mpxa_to_scipy(
        vector_source_glob, ambient_dim=sd.dim
    )
    bound_pressure_vector_source = mpxa.convert_vector_source_mpxa_to_scipy(
        bound_pressure_vector_source_glob, ambient_dim=sd.dim
    )

    # Pick out the part of the vector defining the direction of the grid that lies in
    # the ambient dimensions.
    v = rot_info[:vector_source_dim]
    data = np.tile(v, sd.num_cells)
    indices = np.arange(sd.num_cells * vector_source_dim)
    indptr = np.arange(0, sd.num_cells * vector_source_dim + 1, vector_source_dim)
    rot_mat = sps.csr_matrix(
        (data, indices, indptr), shape=(sd.num_cells, sd.num_cells * vector_source_dim)
    )
    vector_source = vector_source @ rot_mat
    bound_pressure_vector_source = bound_pressure_vector_source @ rot_mat
    return vector_source, bound_pressure_vector_source


class Tpfa(pp.Tpfa):
    """The two-point flux approximation (TPFA) of mpxa, in place of ``pp.Tpfa``.

    Use it wherever ``pp.Tpfa`` is used. It subclasses ``pp.Tpfa``, so that PorePy code
    that tests for the type (``issubclass``, ``isinstance``) accepts it; only
    ``discretize`` is replaced.

    Reads from ``data[pp.PARAMETERS][keyword]``: ``second_order_tensor``, ``bc`` and
    ``ambient_dimension``. Writes to ``data[pp.DISCRETIZATION_MATRICES][keyword]``, a
    new dictionary with ``flux``, ``bound_flux``, ``bound_pressure_cell``,
    ``bound_pressure_face``, ``vector_source`` and ``bound_pressure_vector_source``
    (``scipy.sparse`` matrices). Any other matrix stored under the same keyword is
    lost, so a keyword must not be shared with another discretization.

    1d and 2d grids are rotated into the x axis and the xy plane before the C++ call
    and the vector source is rotated back. Robin conditions and a tensor with a number
    of values other than the number of cells are rejected by the C++ code; the
    parameter ``reconstruct_on_internal_faces`` raises ``NotImplementedError``.
    """

    def discretize(self, sd: pp.Grid, data: dict) -> None:
        """Discretize ``sd`` and store the matrices; see the class documentation.

        Args:
            sd: A grid with geometry computed.
            data: Data dictionary with the parameters and the matrix dictionary.
        """
        parameters = data[pp.PARAMETERS][self.keyword]
        _reject_unsupported_parameters(parameters, _TPFA_PARAMETERS_NOT_SUPPORTED)
        g_cpp, K_cpp, bc_cpp, rot_info = _extract_data_for_discretization(
            sd, parameters
        )

        tpfa_cpp = _mpxa.tpfa(g_cpp, K_cpp, bc_cpp)
        _store_discretization_matrices(sd, data, self.keyword, tpfa_cpp, rot_info)


_FLAG_PARAMETERS = ("reconstruct_on_internal_faces", "update_discretization")
_TPFA_PARAMETERS_NOT_SUPPORTED = ("reconstruct_on_internal_faces",)
_MPFA_PARAMETERS_NOT_SUPPORTED = _TPFA_PARAMETERS_NOT_SUPPORTED + (
    "specified_cells",
    "specified_faces",
    "specified_nodes",
    "update_discretization",
)


def _reject_unsupported_parameters(parameters: dict, keys: tuple[str, ...]) -> None:
    """Raise if ``parameters`` ask for something PorePy computes and mpxa does not.

    ``pp.Tpfa`` and ``pp.Mpfa`` can reconstruct the pressure trace on internal faces
    (``reconstruct_on_internal_faces``), and ``pp.Mpfa`` can discretize a part of the
    grid (``specified_cells``, ``specified_faces``, ``specified_nodes``,
    ``update_discretization``). mpxa always discretizes the whole grid and the boundary
    faces only, so it would silently give other matrices than PorePy's. A key set to
    ``None`` is the same as absent, and so is a flag (``reconstruct_on_internal_faces``,
    ``update_discretization``) that is false, as in PorePy, for example ``0`` or
    ``np.False_``.

    Args:
        parameters: The parameter dictionary of the discretization keyword.
        keys: The parameters that mpxa does not support.

    Raises:
        NotImplementedError: If one of ``keys`` is set to something other than ``None``
            or a false flag.
    """
    for key in keys:
        value = parameters.get(key)
        if value is None or (key in _FLAG_PARAMETERS and not value):
            continue
        if value is not False:
            raise NotImplementedError(f"mpxa does not support the parameter '{key}'.")


def _reject_other_mpfa_eta(sd: pp.Grid, parameters: dict) -> None:
    """Raise if ``parameters`` set ``mpfa_eta`` to other than PorePy's default.

    mpxa places the continuity points at one third of the way from the face centre to
    the node in simplex cells and at the face centre in other cells, which is PorePy's
    default (``determine_eta``, chosen from the grid name) on the grids PorePy builds,
    except grids that PorePy extrudes from a simplex grid (``extrude_grid``), which keep
    the name of the simplex grid, and 1d grids, where the value has no effect. Other
    values are not available. Absent and ``None`` select the default.

    Args:
        sd: The grid to discretize.
        parameters: The parameter dictionary of the discretization keyword.

    Raises:
        NotImplementedError: If ``mpfa_eta`` is set and is not PorePy's default for
            ``sd``.
    """
    eta = parameters.get("mpfa_eta")
    if eta is not None and not np.isclose(eta, _fvutils.determine_eta(sd)):
        raise NotImplementedError(
            f"mpxa does not support the parameter 'mpfa_eta' = {eta}: the "
            f"default of PorePy for this grid is {_fvutils.determine_eta(sd)}."
        )


class Mpfa(pp.Mpfa):
    """The multi-point flux approximation (MPFA) of mpxa, in place of ``pp.Mpfa``.

    Use it wherever ``pp.Mpfa`` is used. It subclasses ``pp.Mpfa``, so that PorePy code
    that tests for the type (``issubclass``, ``isinstance``) accepts it; only
    ``discretize`` is replaced. The parameters, the stored matrices and the handling of
    1d and 2d grids are those of ``mpxa.Tpfa``. The MPFA parameter ``mpfa_eta`` must be
    absent, ``None`` or PorePy's default for the grid (1/3 on simplex grids, 0 on
    others); any other value raises ``NotImplementedError``. Parameters that ask for a
    partial discretization (``specified_cells``, ``specified_faces``,
    ``specified_nodes``, ``update_discretization``) raise ``NotImplementedError``, as
    does ``reconstruct_on_internal_faces``. PorePy's ``update_discretization`` method,
    which re-discretizes part of a grid, is not available and raises
    ``NotImplementedError``; call ``discretize`` again.
    """

    def discretize(self, sd: pp.Grid, data: dict) -> None:
        """Discretize ``sd`` and store the matrices; see the class documentation.

        Args:
            sd: A grid with geometry computed.
            data: Data dictionary with the parameters and the matrix dictionary.
        """
        parameters = data[pp.PARAMETERS][self.keyword]
        _reject_unsupported_parameters(parameters, _MPFA_PARAMETERS_NOT_SUPPORTED)
        _reject_other_mpfa_eta(sd, parameters)
        g_cpp, K_cpp, bc_cpp, rot_info = _extract_data_for_discretization(
            sd, parameters
        )

        mpfa_cpp = _mpxa.mpfa(g_cpp, K_cpp, bc_cpp)
        _store_discretization_matrices(sd, data, self.keyword, mpfa_cpp, rot_info)

    def update_discretization(self, sd: pp.Grid, data: dict) -> None:
        """Not available: PorePy's partial update would act on PorePy's own code.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "mpxa.Mpfa does not implement partial updates; call discretize()."
        )


class TpfaAd(pp.ad.TpfaAd):
    """``pp.ad.TpfaAd`` with mpxa's ``Tpfa`` as the discretization.

    Subclasses ``pp.ad.TpfaAd`` so that it passes as a PorePy discretization.
    The operators (``flux``, ``bound_flux``, ``bound_pressure_cell``,
    ``bound_pressure_face``, ``vector_source`` and ``bound_pressure_vector_source``) are
    the same as those of ``pp.ad.TpfaAd``.

    How to use: in a model, override ``darcy_flux_discretization`` (and
    ``fourier_flux_discretization``) to return
    ``mpxa.TpfaAd(keyword, subdomains, self.nd)``.
    """

    def __init__(self, keyword: str, subdomains: list[pp.Grid], nd: int) -> None:
        """Create the wrapper and its operators.

        Args:
            keyword: Parameter and discretization keyword.
            subdomains: Subdomains the operators act on.
            nd: Dimension of the model (the ambient dimension).
        """
        # The parent's __init__ would build and wrap a pp.Tpfa, so it is not called;
        # the attributes it sets are set here.
        self.subdomains = subdomains
        self._name = "Tpfa"
        self._discretization = Tpfa(keyword)
        self.keyword = keyword

        # Prepare the cpp discretization
        self.flux: Callable[[], MergedOperator]
        self.bound_flux: Callable[[], MergedOperator]
        self.bound_pressure_cell: Callable[[], MergedOperator]
        self.bound_pressure_face: Callable[[], MergedOperator]
        self.vector_source: Callable[[], MergedOperator]
        self.bound_pressure_vector_source: Callable[[], MergedOperator]

        wrap_discretization(self, self._discretization, nd=nd, subdomains=subdomains)


class MpfaAd(pp.ad.MpfaAd):
    """``pp.ad.MpfaAd`` with mpxa's ``Mpfa`` as the discretization.

    Subclasses ``pp.ad.MpfaAd`` so that it passes as a PorePy discretization.
    The operators (``flux``, ``bound_flux``, ``bound_pressure_cell``,
    ``bound_pressure_face``, ``vector_source`` and ``bound_pressure_vector_source``) are
    the same as those of ``pp.ad.MpfaAd``.

    How to use: in a model, override ``darcy_flux_discretization`` (and
    ``fourier_flux_discretization``) to return
    ``mpxa.MpfaAd(keyword, subdomains, self.nd)``.
    """

    def __init__(self, keyword: str, subdomains: list[pp.Grid], nd: int) -> None:
        """Create the wrapper and its operators.

        Args:
            keyword: Parameter and discretization keyword.
            subdomains: Subdomains the operators act on.
            nd: Dimension of the model (the ambient dimension).
        """
        # The parent's __init__ would build and wrap a pp.Mpfa, so it is not called;
        # the attributes it sets are set here.
        self.subdomains = subdomains
        self._name = "Mpfa"
        self._discretization = Mpfa(keyword)
        self.keyword = keyword

        # Prepare the cpp discretization
        self.flux: Callable[[], MergedOperator]
        self.bound_flux: Callable[[], MergedOperator]
        self.bound_pressure_cell: Callable[[], MergedOperator]
        self.bound_pressure_face: Callable[[], MergedOperator]
        self.vector_source: Callable[[], MergedOperator]
        self.bound_pressure_vector_source: Callable[[], MergedOperator]

        wrap_discretization(self, self._discretization, nd=nd, subdomains=subdomains)


class TpsaCouplingIgnoredWarning(UserWarning):
    """A coupling of the stress to a scalar variable that the TPSA model does not
    represent is present in the parameters.

    Raised by ``mpxa.Tpsa.discretize``, as PorePy's TPSA model ignores the coupling:
    in a thermo-poromechanical model with a non-zero thermal expansion the thermal
    stress is missing from the momentum balance. The result reproduces PorePy's. Filter
    this class to silence the warning.
    """


def _unrepresented_couplings(parameters: dict, data: dict) -> list[str]:
    """Keywords of non-zero ``scalar_vector_mappings`` that are not a fluid pressure.

    ``pp.Tpsa`` ignores ``scalar_vector_mappings``; PorePy's TPSA models represent one
    coupling, the fluid pressure, algebraically in the equations (tpsa.pdf eqs. (1.2c),
    (1.3a)). Any other non-zero mapping is lost. The entry of the fluid pressure is
    recognised by its keyword being a diffusive flux keyword, whose parameters hold a
    ``second_order_tensor`` (the permeability); the thermal expansion is keyed by the
    enthalpy keyword, whose parameters do not. The rule misses a thermal coupling stored
    under a keyword that has a ``second_order_tensor`` and reports a fluid pressure
    stored under a keyword without one.

    The mappings are only read: in thermo-poromechanical models the dictionary is shared
    with the parameters of the flow keyword.

    Args:
        parameters: The parameters of the TPSA keyword.
        data: The data dictionary of the grid; its parameters are searched for the
            keyword of each mapping.

    Returns:
        The keywords of the non-zero mappings that are not a fluid pressure.
    """
    mappings = parameters.get("scalar_vector_mappings", {})
    all_parameters = data.get(pp.PARAMETERS, {})
    ignored = []
    for keyword, tensor in mappings.items():
        values = getattr(tensor, "values", tensor)
        if not np.any(np.asarray(values) != 0):
            continue
        if "second_order_tensor" in all_parameters.get(keyword, {}):
            continue
        ignored.append(str(keyword))
    return ignored


class Tpsa(pp.Tpsa):
    """The two-point stress approximation (TPSA) of mpxa, in place of ``pp.Tpsa``.

    Use it wherever ``pp.Tpsa`` is used, for example ``mpxa.Tpsa("mechanics")``; it
    subclasses ``pp.Tpsa``, so ``ndof``, the row and column entities and the matrix
    keys are PorePy's.

    Reads from ``data[pp.PARAMETERS][keyword]``:
        - ``fourth_order_tensor``: only the shear modulus ``mu`` (one positive value per
          cell) is used, as in ``pp.Tpsa``.
        - ``bc``: a ``pp.BoundaryConditionVectorial``. Dirichlet, Neumann and Robin per
          face and component; see ``convert_bc_vectorial_to_mpxa``.

    Writes to ``data[pp.DISCRETIZATION_MATRICES][keyword]``, under the keys of the
    inherited ``*_matrix_key`` attributes, ten ``scipy.sparse.csr_matrix``:
    ``stress``, ``stress_rotation``, ``stress_total_pressure``,
    ``rotation_displacement``, ``rotation_rotation``, ``mass_displacement``,
    ``mass_total_pressure``, ``bound_stress``, ``bound_rotation_displacement`` and
    ``bound_mass_displacement``, with the shapes of ``pp.Tpsa``. Matrices from an
    earlier call under the same keys are replaced, not modified, so references to them
    stay valid.

    Not computed: the four matrices that reconstruct the displacement trace on boundary
    faces (``bound_displacement_cell``, ``bound_displacement_face``,
    ``bound_displacement_rotation_cell``, ``bound_displacement_solid_pressure_cell``).
    ``pp.ad.TpsaAd``, and so the PorePy models, do not use them.

    Grids: 2d and 3d. A 2d grid must lie in a plane parallel to the xy plane; it is not
    rotated into it, as in ``pp.Tpsa``. A 2d grid with a face normal that has a z
    component is rejected with a ``ValueError``: the stress and rotation entries use the
    x and y components of the normals only, and ``pp.Tpsa`` is wrong on tilted grids
    too (pmgbergen/porepy#1873).

    Raises:
        NotImplementedError: For a grid that is not 2d or 3d (as ``pp.Tpsa.ndof``), and
            as ``pp.Tpsa.discretize`` for a basis that is not the identity, a Robin
            weight that is not diagonal, or Robin mixed with Dirichlet or Neumann on a
            face.
        ValueError: From the C++ checks, for example a non-positive shear modulus,
            negative Robin weights, a wrong number of cells or a 2d grid that is not
            parallel to the xy plane.

    Known limits, reproduced from ``pp.Tpsa`` so that the two agree to round-off
    (PorePy issues pmgbergen/porepy#1868, #1869 and #1870):
        - A face with different types in its tangential components in 3d (for example
          Dirichlet and Neumann) gives rotation entries that do not reproduce a linear
          displacement exactly (#1868).
        - Robin conditions are PorePy's own: a constant displacement is not stress free
          (#1869).
        - Mixed conditions on faces that are not aligned with a coordinate axis have the
          same inconsistency in the rotation and solid-mass entries (#1870).
        Pure Neumann problems are discretized without complaint; the singular system is
        the caller's concern.

    Warns:
        TpsaCouplingIgnoredWarning: If ``scalar_vector_mappings`` hold a non-zero
            coupling other than the fluid pressure, see ``_unrepresented_couplings``.

    Memory: the grid geometry is copied into mpxa's grid object on every call; the
    shear modulus and Robin weights are read in place; the boundary condition codes are
    copied (4 bytes per face and component); the output arrays are moved from C++ to
    NumPy and wrapped by the SciPy matrices without copies.
    """

    def discretize(self, sd: pp.Grid, data: dict) -> None:
        """Discretize ``sd`` and store the ten matrices; see the class documentation.

        Args:
            sd: A 2d or 3d grid with geometry computed.
            data: Data dictionary with the parameters and the matrix dictionary.
        """
        if sd.dim not in (2, 3):
            raise NotImplementedError("Tpsa is only implemented for 2d and 3d grids.")
        parameters = data[pp.PARAMETERS][self.keyword]
        ignored = _unrepresented_couplings(parameters, data)
        if ignored:
            warnings.warn(
                "The scalar_vector_mappings hold a non-zero coupling for "
                f"{ignored} that the TPSA model does not represent (for example the "
                "thermal stress); it is ignored, as in PorePy.",
                TpsaCouplingIgnoredWarning,
                stacklevel=2,
            )
        mu = np.ascontiguousarray(parameters["fourth_order_tensor"].mu, dtype=float)
        bc_type, robin_weight = mpxa.convert_bc_vectorial_to_mpxa(
            parameters["bc"], sd.dim
        )

        matrices = _mpxa.tpsa(
            mpxa.convert_grid_to_mpxa(sd), mu, bc_type, robin_weight
        )

        keys = {
            "stress": self.stress_displacement_matrix_key,
            "stress_rotation": self.stress_rotation_matrix_key,
            "stress_total_pressure": self.stress_total_pressure_matrix_key,
            "rotation_displacement": self.rotation_displacement_matrix_key,
            "rotation_rotation": self.rotation_rotation_matrix_key,
            "solid_mass_displacement": self.mass_displacement_matrix_key,
            "solid_mass_total_pressure": self.mass_total_pressure_matrix_key,
            "bound_stress": self.bound_stress_matrix_key,
            "bound_rotation_displacement": self.bound_rotation_displacement_matrix_key,
            "bound_mass_displacement": self.bound_mass_displacement_matrix_key,
        }
        matrix_dictionary = data[pp.DISCRETIZATION_MATRICES][self.keyword]
        for name, (values, indices, indptr, shape) in matrices.items():
            matrix_dictionary[keys[name]] = sps.csr_matrix(
                (values, indices, indptr), shape=shape
            )


class TpsaAd(pp.ad.TpsaAd):
    """``pp.ad.TpsaAd`` with mpxa's ``Tpsa`` as the discretization.

    Subclasses ``pp.ad.TpsaAd`` because PorePy models test
    ``isinstance(self.stress_discretization(sd), pp.ad.TpsaAd)``. Does not call the
    parent's ``__init__``, which would build and wrap a ``pp.Tpsa``; sets the same
    attributes. In a model, override ``stress_discretization`` to return
    ``mpxa.TpsaAd(self.stress_keyword, subdomains, self.nd)``, for example in a class
    mixed into ``TpsaMomentumBalanceMixin``::

        class Model(TpsaMomentumBalanceMixin, MomentumBalance):
            def stress_discretization(self, subdomains):
                return mpxa.TpsaAd(self.stress_keyword, subdomains, self.nd)

    The operators (``stress_displacement``, ``bound_stress``, ``stress_rotation``,
    ``stress_total_pressure``, ``rotation_displacement``, ``rotation_rotation``,
    ``bound_rotation_displacement``, ``mass_total_pressure``, ``mass_displacement`` and
    ``bound_mass_displacement``) are those of ``pp.ad.TpsaAd``; they wrap the matrices
    written by ``mpxa.Tpsa``. The four displacement-trace reconstruction matrices are
    not available, which no PorePy model needs.

    Args:
        keyword: Parameter and discretization keyword.
        subdomains: Subdomains the operators act on.
        nd: Dimension of the model (the ambient dimension).
    """

    def __init__(self, keyword: str, subdomains: list[pp.Grid], nd: int) -> None:
        self.subdomains = subdomains
        self._discretization = Tpsa(keyword)
        self._name = "Tpsa"
        self.keyword = keyword

        self.stress_displacement: Callable[[], MergedOperator]
        self.bound_stress: Callable[[], MergedOperator]
        self.stress_rotation: Callable[[], MergedOperator]
        self.stress_total_pressure: Callable[[], MergedOperator]
        self.rotation_displacement: Callable[[], MergedOperator]
        self.rotation_rotation: Callable[[], MergedOperator]
        self.bound_rotation_displacement: Callable[[], MergedOperator]
        self.mass_total_pressure: Callable[[], MergedOperator]
        self.mass_displacement: Callable[[], MergedOperator]
        self.bound_mass_displacement: Callable[[], MergedOperator]

        wrap_discretization(self, self._discretization, nd=nd, subdomains=subdomains)
