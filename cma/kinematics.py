"""
Kinematic model of a coordinate-motion assembly (paper Sec. 3).

Every part P_i moves with an infinitesimal rigid motion Y_i = [t_i, w_i] (translation,
rotation). Part FIXED_PART is held still, so the assembly motion is the stacked vector
Y = [Y_1, ..., Y_{K-1}] with n = 6(K-1) entries, and every other velocity is relative to it.
"""

from itertools import combinations

import numpy as np
from scipy.optimize import linprog


FIXED_PART = 0
ZERO_TOLERANCE = 1e-6


# ----------------------------------------------------------------------------------------
# Linear algebra helpers
# ----------------------------------------------------------------------------------------

def gram_schmidt(seed_vectors, dimension, tolerance=1e-8):
    """
    Orthonormal basis of R^dimension (as rows) whose leading vectors span `seed_vectors`.
    The standard basis vectors are used to fill in the remaining directions.
    """
    candidates = [np.asarray(vector, dtype=float) for vector in seed_vectors]
    candidates += list(np.eye(dimension))

    basis = []
    for vector in candidates:
        residual = vector.copy()
        for _ in range(2):                                  # second pass for stability
            for axis in basis:
                residual -= residual.dot(axis) * axis

        norm = np.linalg.norm(residual)
        if norm > tolerance:
            basis.append(residual / norm)

        if len(basis) == dimension:
            break

    return np.array(basis)


def orthogonal_complement(vector):
    """Basis matrix E (n x n-1) of the subspace orthogonal to `vector`."""
    return gram_schmidt([vector], len(vector))[1:].T


def numerical_rank(matrix, relative_tolerance=1e-6):
    if matrix.size == 0:
        return 0

    singular_values = np.linalg.svd(matrix, compute_uv=False)
    return int(np.count_nonzero(singular_values > relative_tolerance * singular_values[0]))


# ----------------------------------------------------------------------------------------
# Motions and contact constraints
# ----------------------------------------------------------------------------------------

def target_motion(directions):
    """
    Y* in R^{6(K-1)}: every part translates along its direction, relative to the fixed
    part, with zero rotation.
    """
    relative_directions = directions - directions[FIXED_PART]
    moving_directions = np.delete(relative_directions, FIXED_PART, axis=0)
    zero_rotations = np.zeros_like(moving_directions)

    return np.hstack([moving_directions, zero_rotations]).ravel()


def contact_matrix(part_i, part_j, points, normals, num_parts):
    """
    Contact matrix B of Eq. (1). Each point-plane contact (normal pointing from P_j into
    P_i) gives the non-penetration row

        n . [(t_i - t_j) + (w_i - w_j) x r] >= 0,

    i.e. coefficients [n, r x n] on Y_i and the negated coefficients on Y_j.
    """
    num_contacts = len(points)
    rows = np.zeros((num_contacts, 6 * num_parts))
    wrenches = np.hstack([normals, np.cross(points, normals)])

    row_index = np.arange(num_contacts)[:, None]
    block = np.arange(6)[None, :]
    np.add.at(rows, (row_index, 6 * np.asarray(part_i)[:, None] + block), wrenches)
    np.add.at(rows, (row_index, 6 * np.asarray(part_j)[:, None] + block), -wrenches)

    fixed_columns = np.arange(6 * FIXED_PART, 6 * FIXED_PART + 6)
    return np.delete(rows, fixed_columns, axis=1)


# ----------------------------------------------------------------------------------------
# Deadlock test and kinematic energy
# ----------------------------------------------------------------------------------------

def deadlock_test(contact_rows):
    """
    Linear program (4):   max sum(t)   s.t.   B Y >= t,   0 <= t_i <= 1.

    Returns the optimal objective (0 means the assembly is in deadlock) and a motion Y.
    """
    num_rows, num_variables = contact_rows.shape
    if num_rows == 0:
        return 0.0, np.zeros(num_variables)

    cost = np.concatenate([np.zeros(num_variables), -np.ones(num_rows)])
    inequality = np.hstack([-contact_rows, np.eye(num_rows)])           # t - B Y <= 0
    bounds = [(None, None)] * num_variables + [(0.0, 1.0)] * num_rows

    result = linprog(cost, A_ub=inequality, b_ub=np.zeros(num_rows),
                     bounds=bounds, method="highs")

    if not result.success:
        return float(num_rows), np.zeros(num_variables)

    return -result.fun, result.x[:num_variables]


def kinematic_energy(sliding_rows, complement_basis):
    """
    E_kinematic: the deadlock measure of the projected matrix B~ = B_sld E (Eq. 3). It is
    zero when B~ is in deadlock; full column rank of B~ is checked separately
    (is_full_rank) on the members that reach zero.
    """
    deadlock_measure, _ = deadlock_test(sliding_rows @ complement_basis)
    return deadlock_measure


def is_full_rank(sliding_rows, complement_basis):
    """True when B~ = B_sld E has full column rank (the second validity condition)."""
    projected_rows = sliding_rows @ complement_basis
    return numerical_rank(projected_rows) == projected_rows.shape[1]


# ----------------------------------------------------------------------------------------
# Algorithm 1: unique coordinate motion test
# ----------------------------------------------------------------------------------------

def verify_unique_coordinate_motion(contact_rows, num_parts):
    """
    Algorithm 1. Returns (is_unique, reason, motion) where motion is the found
    disassembly motion Y* normalized to unit length.
    """
    measure, motion = deadlock_test(contact_rows)
    if measure < ZERO_TOLERANCE or np.linalg.norm(motion) < ZERO_TOLERANCE:
        return False, "assembly is in deadlock", None

    motion = motion / np.linalg.norm(motion)

    part_motions = np.vstack([np.zeros(6), motion.reshape(num_parts - 1, 6)])
    for i, j in combinations(range(num_parts), 2):
        if np.linalg.norm(part_motions[i] - part_motions[j]) < ZERO_TOLERANCE:
            return False, f"parts {i} and {j} move together (not coordinate motion)", motion

    contact_velocities = contact_rows @ motion
    is_sliding = np.abs(contact_velocities) < ZERO_TOLERANCE
    is_separating = contact_velocities >= ZERO_TOLERANCE

    projected_rows = contact_rows[is_sliding] @ orthogonal_complement(motion)
    sliding_measure, _ = deadlock_test(projected_rows)
    full_rank = numerical_rank(projected_rows) == projected_rows.shape[1]

    if sliding_measure > ZERO_TOLERANCE or not full_rank:
        return False, "sliding condition fails", motion

    if not np.any(is_separating):
        return False, "separating condition fails", motion

    return True, "unique coordinate motion", motion
