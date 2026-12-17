"""
Contact model (paper Sec. 4.1, 5.1 and 5.2).

All geometry here lives in normalized coordinates: the reference sphere is the unit sphere
at the origin (x = (x_world - C_ref) / R).

A contact face between parts P_i and P_j is a line segment along the relative velocity
t_ij = t_i - t_j, offset along a direction d perpendicular to t_ij. Each face is described
by four design parameters:

    position    in [0, 1]       where the segment center c sits along the boundary arc
    angle       in [-pi, pi)    rotation of d around t_ij (0 = toward the sphere center)
    extent_back in [0, l_max]   segment length behind c (against t_ij)
    extent_front in [0, l_max]  segment length in front of c (along t_ij)
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .kinematics import gram_schmidt


PARAMETERS_PER_FACE = 4
POSITION, ANGLE, EXTENT_BACK, EXTENT_FRONT = range(PARAMETERS_PER_FACE)


@dataclass
class BoundaryArc:
    """The great-circle arc gamma_ij where the regions F_i and F_j meet on the sphere."""

    part_i: int
    part_j: int
    slide_axis: np.ndarray       # unit t_ij, the splitting-plane normal, points into F_i
    samples: np.ndarray          # (N, 3) candidate contact centers, ordered along the arc
    start_junction: np.ndarray = None   # exact arc ends before trimming, where three regions
    end_junction: np.ndarray = None     # meet; None when the arc is a full great circle

    @property
    def is_closed(self):
        return self.start_junction is None

    def point_at(self, position):
        index = int(round(np.clip(position, 0.0, 1.0) * (len(self.samples) - 1)))
        return self.samples[index]


@dataclass
class ContactFace:
    """
    A planar polygon on the interface of P_i and P_j. Normal points from P_j into P_i.

    kind is "contact" for the designed sliding faces, and for the faces that close each
    part's volume (volumes.py): "connecting" (between consecutive contact faces), "core"
    (inner edges joined to C_ref) and "outer" (outer edges pushed past the mesh).
    """

    part_i: int
    part_j: int
    corners: np.ndarray          # (4, 3) in polygon order; (3, 3) for "core" triangles
    normal: np.ndarray           # (3,)
    kind: str = "contact"


# ----------------------------------------------------------------------------------------
# Initialization: partition the reference sphere into boundary arcs
# ----------------------------------------------------------------------------------------

def sample_boundary_arcs(directions, resolution_degrees=1.0, end_margin=0.0, is_inside=None):
    """
    For every pair (i, j), sample the great circle of the splitting plane (t_i - t_j).x = 0,
    x(phi) = cos(phi) u + sin(phi) v, and keep the arc where (t_i - t_k).x >= 0 for all other
    parts k. Pairs whose regions do not touch have no arc and are not in contact.

    `end_margin` trims that fraction of the arc at both ends: the ends are junctions where
    three parts meet, and faces centered there crowd the faces of the other pairs.

    is_inside(points) -> bool mask, if given, further restricts each open arc's samples to
    its longest contiguous stretch inside the shape, so contact faces are centered where
    there is material (with the reference sphere at the center of mass, much of the sphere
    can be outside a non-convex shape such as a torus). Arcs with no sample inside, and
    closed arcs, are left as they are.
    """
    num_parts = len(directions)
    angles = np.radians(np.arange(-180.0, 180.0, resolution_degrees))

    arcs = []
    for i, j in combinations(range(num_parts), 2):
        relative_velocity = directions[i] - directions[j]
        slide_axis = relative_velocity / np.linalg.norm(relative_velocity)

        u, v = gram_schmidt([slide_axis], 3)[1:]
        circle = np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v)

        other_parts = [k for k in range(num_parts) if k not in (i, j)]
        separations = circle @ (directions[i] - directions[other_parts]).T
        in_region = np.all(separations >= -1e-9, axis=1)

        if not np.any(in_region):
            continue

        samples = contiguous_run(circle, in_region)
        start_junction = end_junction = None
        if not np.all(in_region):
            constraint_normals = directions[i] - directions[other_parts]
            start_junction = exact_junction(samples[0], slide_axis, constraint_normals)
            end_junction = exact_junction(samples[-1], slide_axis, constraint_normals)

            trim = int(end_margin * len(samples))
            samples = samples[trim:len(samples) - trim]

            if is_inside is not None and len(samples):
                samples = longest_true_run(samples, is_inside(samples))

        if len(samples) < 2:
            continue

        arcs.append(BoundaryArc(i, j, slide_axis, samples, start_junction, end_junction))

    return arcs


def exact_junction(end_sample, splitting_normal, constraint_normals):
    """
    The exact point where an arc leaves its region: on the splitting plane and on the
    constraint plane (t_i - t_k).x = 0 that is tightest at the last sampled point. Both
    planes pass through the origin, so the point lies on their intersection line, on the
    side of the sample.
    """
    tightest = constraint_normals[int(np.argmin(np.abs(constraint_normals @ end_sample)))]
    line = np.cross(splitting_normal, tightest)
    line /= np.linalg.norm(line)

    return line if line @ end_sample >= 0.0 else -line


def longest_true_run(samples, mask):
    """The longest contiguous run of masked samples of an open run (all if none is masked)."""
    best, start = (0, 0), None
    for index, inside in enumerate(list(mask) + [False]):
        if inside and start is None:
            start = index
        elif not inside and start is not None:
            if index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    return samples[best[0]:best[1]] if best[1] > best[0] else samples


def contiguous_run(samples, mask):
    """The masked samples of a closed loop, reordered so they form one contiguous run."""
    if np.all(mask):
        return samples

    run_starts = np.flatnonzero(mask & ~np.roll(mask, 1))
    shift = run_starts[0]

    return np.roll(samples, -shift, axis=0)[np.roll(mask, -shift)]


# ----------------------------------------------------------------------------------------
# Design parameters -> contact proxies
# ----------------------------------------------------------------------------------------

def parameter_bounds(num_faces, max_extent):
    """Lower/upper bounds of the flat parameter vector and a mask of periodic entries."""
    lower = np.tile([0.0, -np.pi, 0.0, 0.0], num_faces)
    upper = np.tile([1.0, np.pi, max_extent, max_extent], num_faces)
    is_periodic = np.tile([False, True, False, False], num_faces)

    return lower, upper, is_periodic


def face_frames(arcs, face_counts, parameters):
    """
    Per-face frame, vectorized over all faces: the center c on its arc, the slide axis
    t_ij and the offset direction d(theta). d is the default direction (from c toward the
    sphere center, i.e. -c, which is orthogonal to t_ij since c lies in the splitting
    plane) rotated by theta around t_ij.

    Returns centers, slide_axes, offsets (F, 3) and extent_back, extent_front (F,).
    """
    face_arcs = [arc for arc, count in zip(arcs, face_counts) for _ in range(count)]
    position, angle, extent_back, extent_front = parameters.reshape(-1, PARAMETERS_PER_FACE).T

    centers = np.array([arc.point_at(p) for arc, p in zip(face_arcs, position)])
    slide_axes = np.array([arc.slide_axis for arc in face_arcs])

    toward_center = -centers
    sideways = np.cross(slide_axes, toward_center)
    offsets = np.cos(angle)[:, None] * toward_center + np.sin(angle)[:, None] * sideways

    return centers, slide_axes, offsets, extent_back, extent_front


def contact_face_geometry(arcs, face_counts, parameters, offset_widths):
    """
    Square-patch contact proxies (Eq. 5), vectorized over all faces. With the frame of
    face_frames, the segment endpoints are

        p0 = c - extent_back t_ij,      p1 = c + extent_front t_ij,

    and the corners are q = p_zeta + w_eta d for w_eta in offset_widths = (w0 <= 0, w1 >= 0).
    The face normal t_ij x d points from P_j into P_i.

    Returns part_i (F,), part_j (F,), corners (F, 4, 3), normals (F, 3).
    """
    centers, slide_axes, offsets, extent_back, extent_front = face_frames(arcs, face_counts, parameters)

    segment_starts = centers - extent_back[:, None] * slide_axes
    segment_ends = centers + extent_front[:, None] * slide_axes

    inner_width, outer_width = offset_widths
    corners = np.stack([
        segment_starts + inner_width * offsets,
        segment_ends + inner_width * offsets,
        segment_ends + outer_width * offsets,
        segment_starts + outer_width * offsets,
    ], axis=1)
    normals = np.cross(slide_axes, offsets)

    part_i = np.array([arc.part_i for arc, count in zip(arcs, face_counts) for _ in range(count)])
    part_j = np.array([arc.part_j for arc, count in zip(arcs, face_counts) for _ in range(count)])

    return part_i, part_j, corners, normals


def build_contact_faces(arcs, face_counts, parameters, offset_widths):
    """The contact proxies as a list of ContactFace."""
    geometry = contact_face_geometry(arcs, face_counts, parameters, offset_widths)
    return [ContactFace(int(i), int(j), corners, normal) for i, j, corners, normal in zip(*geometry)]


# ----------------------------------------------------------------------------------------
# Contact points for the contact matrix B
# ----------------------------------------------------------------------------------------

def face_contacts(part_i, part_j, corners, normals):
    """Point-plane contacts at the four corners of each face: (part_i, part_j, points, normals)."""
    return (np.repeat(part_i, 4), np.repeat(part_j, 4),
            corners.reshape(-1, 3), np.repeat(normals, 4, axis=0))
