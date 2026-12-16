import porepy as pp
from . import _mpxa
import numpy as np
import scipy.sparse as sps


def convert_matrix_scipy_to_mpxa(
    sparse_matrix: sps.csr_matrix | sps.csr_array, csc: bool = False
) -> _mpxa.CompressedDataStorageDouble | _mpxa.CompressedDataStorageInt:
    """
    Parameters:
        sparse_matrix: Input matrix in the csr format.
        csc: Flag to indicate that the underlying c++ storage should store both the csc
            and csr formats. The input matrix must still be passed in the csr format.

    """
    if sparse_matrix.format != "csr":
        raise ValueError(
            "Expected sparse_matrix to be in CSR format, "
            f"got format {sparse_matrix.format!r}."
        )
    dtype = sparse_matrix.data.dtype
    if np.issubdtype(dtype, np.integer):
        matrix_class = _mpxa.CompressedDataStorageInt
    elif np.issubdtype(dtype, np.floating):
        matrix_class = _mpxa.CompressedDataStorageDouble
    else:
        raise ValueError(f"Unsupported data type {dtype} for sparse matrix.")

    return matrix_class(
        sparse_matrix.shape[0],
        sparse_matrix.shape[1],
        np.ascontiguousarray(sparse_matrix.indptr),
        np.ascontiguousarray(sparse_matrix.indices),
        np.ascontiguousarray(sparse_matrix.data),
        csc,
    )


def convert_matrix_mpxa_to_scipy(
    mpxa_matrix: _mpxa.CompressedDataStorageInt | _mpxa.CompressedDataStorageDouble,
) -> sps.csr_matrix:
    """Convert an mpxa.CompressedDataStorage to a scipy sparse matrix."""
    if isinstance(mpxa_matrix, _mpxa.CompressedDataStorageInt):
        dtype = int
    elif isinstance(mpxa_matrix, _mpxa.CompressedDataStorageDouble):
        dtype = float
    else:
        raise ValueError(
            f"Unsupported mpxa matrix type {type(mpxa_matrix)} for conversion."
        )

    mat = sps.csr_matrix(
        (mpxa_matrix.data(), mpxa_matrix.col_idx(), mpxa_matrix.row_ptr()),
        shape=(mpxa_matrix.num_rows(), mpxa_matrix.num_cols()),
        dtype=dtype,
    )
    mat.eliminate_zeros()
    return mat


def convert_vector_source_mpxa_to_scipy(
    mpxa_matrix: _mpxa.CompressedDataStorageDouble, ambient_dim: int
) -> sps.csr_matrix:
    """Special treatment of the `vector_source` matrix. In mpxa (C++ code), the ambient
    dimension for the vector source discretization is always set to 3. It breaks with
    the standard PorePy implementation in the case where the computational domain is 1D
    or 2D.

    This function trims the extra dimension to stay consistent with PorePy.
    """
    result_mat = convert_matrix_mpxa_to_scipy(mpxa_matrix=mpxa_matrix)
    if ambient_dim == 3:
        return result_mat
    mask = np.ones(result_mat.shape[1], dtype=bool)
    if ambient_dim <= 2:
        # Skipping each 3rd element (z-axis).
        mask[2::3] = False
    if ambient_dim <= 1:
        # Skipping each 2nd element (y-axis).
        mask[1::3] = False

    return result_mat[:, mask]


def convert_grid_to_mpxa(source_grid: pp.Grid) -> _mpxa.Grid:
    dim = source_grid.dim
    nodes = source_grid.nodes.T
    cell_faces = convert_matrix_scipy_to_mpxa(source_grid.cell_faces.tocsr(), csc=True)
    face_nodes = convert_matrix_scipy_to_mpxa(source_grid.face_nodes.tocsr(), csc=True)
    target_grid = _mpxa.Grid(dim, nodes, cell_faces, face_nodes)
    target_grid.set_cell_volumes(np.ascontiguousarray(source_grid.cell_volumes))
    target_grid.set_face_areas(np.ascontiguousarray(source_grid.face_areas))
    target_grid.set_face_normals(np.ascontiguousarray(source_grid.face_normals.T))
    target_grid.set_cell_centers(np.ascontiguousarray(source_grid.cell_centers.T))
    target_grid.set_face_centers(np.ascontiguousarray(source_grid.face_centers.T))
    return target_grid


def convert_tensor_to_mpxa(
    T: pp.SecondOrderTensor, dim: int
) -> _mpxa.SecondOrderTensor:
    """Convert a SecondOrderTensor to the mpxa format."""

    # The underlying array should be contiguous.
    values = np.ascontiguousarray(T.values)

    if dim == 0:
        return _mpxa.SecondOrderTensor(0, values[0, 0].size, values[0, 0])
    elif dim == 1:
        return _mpxa.SecondOrderTensor(1, values[0, 0].size, values[0, 0])
    elif dim == 2:
        # The storage is chosen by exact tests: equality only selects a more general
        # format than needed, never one that drops information. No tolerance is used,
        # since any absolute one would discard tensors with small values.
        if np.any(values[0, 1] != 0):
            # This is a full tensor in 2d.
            return _mpxa.SecondOrderTensor(
                dim,
                values[0, 0].size,
                values[0, 0],
                values[1, 1],
                values[0, 1],
            )
        elif np.any(values[0, 0] != values[1, 1]):
            # This is an anisotropic, but diagonal tensor in 2d.
            return _mpxa.SecondOrderTensor(
                dim,
                values[0, 0].size,
                values[0, 0],
                values[1, 1],
            )
        else:
            # This is an isotropic tensor in 2d.
            return _mpxa.SecondOrderTensor(
                dim,
                values[0, 0].size,
                values[0, 0],
            )
    elif dim == 3:
        # Exact tests, as in 2d.
        if (
            np.any(values[0, 1] != 0)
            or np.any(values[0, 2] != 0)
            or np.any(values[1, 2] != 0)
        ):
            # This is a full tensor in 3d.
            return _mpxa.SecondOrderTensor(
                dim,
                values[0, 0].size,
                values[0, 0],
                values[1, 1],
                values[2, 2],
                values[0, 1],
                values[0, 2],
                values[1, 2],
            )
        elif np.any(values[0, 0] != values[1, 1]) or np.any(
            values[0, 0] != values[2, 2]
        ):
            # This is an anisotropic, but diagonal tensor in 3d.
            return _mpxa.SecondOrderTensor(
                dim,
                values[0, 0].size,
                values[0, 0],
                values[1, 1],
                values[2, 2],
            )
        else:
            # This is an isotropic tensor in 3d.
            return _mpxa.SecondOrderTensor(
                dim,
                values[0, 0].size,
                values[0, 0],
            )
    else:
        raise ValueError(
            f"Unsupported dimension {dim} for SecondOrderTensor conversion."
        )


def convert_bc_to_mpxa(bc: pp.BoundaryCondition) -> dict[int, _mpxa.BoundaryCondition]:
    """Convert a BoundaryCondition to the mpxa format."""
    bc_map: dict[int, _mpxa.BoundaryCondition] = {}

    for fi in range(bc.num_faces):
        if bc.is_dir[fi]:
            bc_map[fi] = _mpxa.BoundaryCondition.Dirichlet
        elif bc.is_neu[fi]:
            bc_map[fi] = _mpxa.BoundaryCondition.Neumann
        elif bc.is_rob[fi]:
            bc_map[fi] = _mpxa.BoundaryCondition.Robin
        else:
            # This should be an internal face.
            pass

    return bc_map


def convert_bc_vectorial_to_mpxa(
    bc: pp.BoundaryConditionVectorial, nd: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Convert PorePy's vectorial displacement conditions to ``_mpxa.tpsa`` arrays.

    Args:
        bc: Conditions with ``is_dir``, ``is_neu``, ``is_rob`` of shape
            ``(nd, num_faces)``, ``robin_weight`` of shape ``(nd, nd, num_faces)``
            and ``basis``.
        nd: Dimension of the grid.

    Returns:
        ``(bc_type, robin_weight)``. ``bc_type`` is int32 with ``nd * num_faces``
        entries; entry ``nd * f + a`` is the ``BoundaryCondition`` code (Dirichlet 0,
        Neumann 1, Robin 2) of component ``a`` of face ``f``. A face that is neither
        Robin nor Neumann is Dirichlet, as in PorePy. ``robin_weight`` is the float64
        diagonal of the Robin weight with the same layout (a copy), or None if no face
        is Robin.

    Raises:
        NotImplementedError: As ``pp.Tpsa.discretize``, if the basis is not the
            identity, if a Robin weight is not diagonal, or if Robin is mixed with
            Dirichlet or Neumann on a face. The checks are vectorised NumPy over
            ``nd * num_faces`` entries.
    """
    _check_supported_conditions(bc)

    bc_type = np.zeros((nd, bc.is_dir.shape[1]), dtype=np.int32)
    bc_type[bc.is_neu[:nd]] = int(_mpxa.BoundaryCondition.Neumann)
    bc_type[bc.is_rob[:nd]] = int(_mpxa.BoundaryCondition.Robin)

    robin_weight = None
    if np.any(bc.is_rob[:nd]):
        diagonal = np.einsum("aaf->af", bc.robin_weight[:nd, :nd, :])
        robin_weight = np.ascontiguousarray(diagonal.ravel("F"), dtype=float)
    return np.ascontiguousarray(bc_type.ravel("F")), robin_weight


def _check_supported_conditions(bc: pp.BoundaryConditionVectorial) -> None:
    """Raise NotImplementedError for conditions that TPSA does not support.

    Mirrors the checks of ``pp.Tpsa.discretize``, which C++ cannot make because it only
    sees the diagonal. Off-diagonal entries are tested for being non-zero, not for
    being positive.
    """
    n = bc.basis.shape[0]
    off_diagonal = ~np.eye(n, dtype=bool)
    if np.any(bc.basis[off_diagonal] != 0) or np.any(
        np.einsum("aaf->af", bc.basis) != 1
    ):
        raise NotImplementedError(
            "Have not implemented Robin conditions with a non-trivial basis."
        )
    if np.any(bc.robin_weight[off_diagonal] != 0):
        raise NotImplementedError(
            "Non-diagonal Robin weights have not been implemented."
        )
    if np.any(np.any(bc.is_rob, axis=0) & ~np.all(bc.is_rob, axis=0)):
        raise NotImplementedError(
            "Mixing Robin with Dirichlet or Neumann conditions is not implemented."
        )
