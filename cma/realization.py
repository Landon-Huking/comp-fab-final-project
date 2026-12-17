"""
Geometry realization (paper Sec. 5.3) of a kinematic candidate.

The candidate's contact faces are first closed into part volumes (volumes.py): connecting
faces between consecutive contact faces, inner edges joined to C_ref, outer edges pushed
past the mesh. The checks then run on those final faces, in normalized coordinates:

    Collision    strips around a part that intersect: resolved inside the construction
                 (offset bisection, then shorter contact segments); the candidate is
                 rejected if that fails. Then any two final faces that intersect (they
                 may belong to polylines that share no part): repair by narrowing the
                 nearby contact faces (extents *= repair_shrink) and rebuilding.
    Fragility    on each part's band of strips (ContactFragileTest in the reference):
                 consecutive strips meeting at an interior dihedral angle below tau_a, or a
                 strip's shared edge lying within tau_d of a non-neighbouring strip.
                 Repair: translate the nearby contact faces along their arc toward its
                 middle (position += repair_shift) and rebuild.
    Algorithm 1  on contacts sampled from the contact, connecting and core faces where
                 they lie inside the shape.

Connectivity can only be judged on the booleaned parts: `count_components`.
"""

import numpy as np

from .contacts import EXTENT_BACK, EXTENT_FRONT, PARAMETERS_PER_FACE, POSITION
from .kinematics import contact_matrix, verify_unique_coordinate_motion
from .volumes import build_part_boundaries, non_adjacent_pairs, triangles_intersect, unit


# ----------------------------------------------------------------------------------------
# Collision
# ----------------------------------------------------------------------------------------

def colliding_faces(faces, tolerance=1e-9):
    """Indices of faces that intersect another face they share no corner with."""
    triangles, owners = [], []
    for index, face in enumerate(faces):
        corners = face.corners
        triangles.append(corners[[0, 1, 2]])
        owners.append(index)
        if len(corners) == 4:
            triangles.append(corners[[0, 2, 3]])
            owners.append(index)

    triangles, owners = np.array(triangles), np.array(owners)
    a, b = np.triu_indices(len(triangles), k=1)
    a, b = a[owners[a] != owners[b]], b[owners[a] != owners[b]]

    corner_gaps = np.linalg.norm(triangles[a][:, :, None] - triangles[b][:, None, :], axis=3)
    apart = ~(corner_gaps < tolerance).any(axis=(1, 2))
    a, b = a[apart], b[apart]

    hits = triangles_intersect(triangles[a], triangles[b])
    return sorted(set(owners[a[hits]]) | set(owners[b[hits]]))


# ----------------------------------------------------------------------------------------
# Fragility
# ----------------------------------------------------------------------------------------

def interior_dihedral(first, second, into_first):
    """
    Angle of material between two consecutive strips of a part's band. `first` ends and
    `second` starts at the shared edge (first[1], first[2]) == (second[0], second[3]);
    `into_first` is first's normal pointing into the part.
    """
    edge_start, edge_end = first[1], first[2]
    axis = unit(edge_end - edge_start)

    def away_from_edge(quad):
        spoke = quad.mean(axis=0) - edge_start
        return unit(spoke - (spoke @ axis) * axis)

    to_first, to_second = away_from_edge(first), away_from_edge(second)
    opening = np.arccos(np.clip(to_first @ to_second, -1.0, 1.0))

    return opening if into_first @ to_second > 0.0 else 2.0 * np.pi - opening


def point_quad_distance(point, quad):
    """Distance from a point to a planar quad (as two triangles)."""
    return min(point_triangle_distance(point, quad[[0, 1, 2]]),
               point_triangle_distance(point, quad[[0, 2, 3]]))


def point_triangle_distance(point, triangle):
    a, b, c = triangle
    normal = np.cross(b - a, c - a)
    area = np.linalg.norm(normal)
    if area < 1e-12:
        return min(segment_distance(point, p, q) for p, q in ((a, b), (b, c), (c, a)))

    normal /= area
    projected = point - ((point - a) @ normal) * normal
    inside = all(np.cross(q - p, projected - p) @ normal >= 0.0 for p, q in ((a, b), (b, c), (c, a)))
    if inside:
        return abs((point - a) @ normal)

    return min(segment_distance(point, p, q) for p, q in ((a, b), (b, c), (c, a)))


def segment_distance(point, start, end):
    segment = end - start
    t = np.clip((point - start) @ segment / max(segment @ segment, 1e-24), 0.0, 1.0)
    return np.linalg.norm(point - (start + t * segment))


def fragile_strips(boundaries, min_thickness, min_dihedral):
    """(polyline index, edge) of every strip involved in a fragile spot."""
    fragile = set()

    for part in boundaries.chains:
        strips = boundaries.chain_strips(part)
        count = len(strips)
        quads = [quad for _, _, quad in strips]
        into_part = [unit(np.cross(quad[1] - quad[0], quad[0] - quad[3])) for quad in quads]

        for k in range(count):
            following = (k + 1) % count
            if interior_dihedral(quads[k], quads[following], into_part[k]) < min_dihedral:
                fragile.update((strips[k][:2], strips[following][:2]))

        for a, b in zip(*non_adjacent_pairs(count)):
            for near, far in ((a, b), (b, a)):
                trailing, leading = quads[near][[1, 2]], quads[near][[0, 3]]
                for edge in (trailing, leading):
                    if all(point_quad_distance(point, quads[far]) < min_thickness for point in edge):
                        fragile.update((strips[near][:2], strips[far][:2]))

    return fragile


# ----------------------------------------------------------------------------------------
# Contacts for Algorithm 1
# ----------------------------------------------------------------------------------------

def sample_polygon(corners, samples_per_side=5):
    """Grid of points over a quad (bilinear) or a triangle (barycentric)."""
    weights = np.linspace(0.0, 1.0, samples_per_side)
    s, t = (grid.ravel()[:, None] for grid in np.meshgrid(weights, weights))

    if len(corners) == 4:
        q0, q1, q2, q3 = corners
        return (1 - s) * (1 - t) * q0 + s * (1 - t) * q1 + s * t * q2 + (1 - s) * t * q3

    keep = (s + t <= 1.0).ravel()
    a, b, c = corners
    return (a + s * (b - a) + t * (c - a))[keep]


def interface_contacts(faces, is_inside):
    """
    Point-plane contacts sampled over the contact, connecting and core faces, kept where
    is_inside(points) says they lie inside the shape (only there do the parts touch).
    """
    part_i, part_j, points, normals = [], [], [], []

    for face in faces:
        if face.kind == "outer":
            continue

        samples = sample_polygon(face.corners)
        samples = samples[is_inside(samples)]
        part_i += [face.part_i] * len(samples)
        part_j += [face.part_j] * len(samples)
        points.append(samples)
        normals += [face.normal] * len(samples)

    if not points:
        points = [np.zeros((0, 3))]
    return (np.array(part_i, dtype=int), np.array(part_j, dtype=int), np.vstack(points),
            np.array(normals, dtype=float).reshape(-1, 3))


# ----------------------------------------------------------------------------------------
# Connectivity (for the booleaned parts)
# ----------------------------------------------------------------------------------------

def count_components(bm):
    """Number of connected components of a bmesh (run on each part after slicing)."""
    unvisited = set(bm.verts)
    components = 0

    while unvisited:
        components += 1
        stack = [unvisited.pop()]
        while stack:
            vert = stack.pop()
            for edge in vert.link_edges:
                neighbor = edge.other_vert(vert)
                if neighbor in unvisited:
                    unvisited.remove(neighbor)
                    stack.append(neighbor)

    return components


# ----------------------------------------------------------------------------------------
# Realization of one kinematic candidate
# ----------------------------------------------------------------------------------------

def realize_candidate(arcs, face_counts, parameters, num_parts, settings, construction,
                      min_thickness, is_inside, stats=None):
    """
    Close the candidate's contact faces into part volumes, check the final faces for
    collision and fragility (repairing by narrowing colliding contact faces and moving
    fragile ones along their arcs) and verify the result with Algorithm 1 on the contacts
    inside the shape (is_inside: normalized points -> bool mask).
    Returns PartBoundaries (normalized coordinates) or None if rejected. stats, a
    collections.Counter if given, counts each rejection under its reason.
    """
    def reject(reason):
        if stats is not None:
            stats[reason] += 1
        return None

    parameters = parameters.reshape(-1, PARAMETERS_PER_FACE).copy()
    min_dihedral = np.radians(settings.min_dihedral_degrees)

    for _ in range(settings.max_repair_steps + 1):
        boundaries = build_part_boundaries(arcs, face_counts, parameters, num_parts, construction)
        if boundaries is None:                       # strips collide however they are offset
            return reject("strips around a part self-intersect")
        parameters = boundaries.parameters

        def contact_faces_near(strips):
            return sorted({face for index, edge in strips
                           for face in boundaries.polylines[index].faces_next_to_edge(edge)})

        colliding = contact_faces_near(boundaries.face_sources[face]
                                       for face in colliding_faces(boundaries.faces))
        fragile = contact_faces_near(fragile_strips(boundaries, min_thickness, min_dihedral))
        if not colliding and not fragile:
            break

        parameters[colliding, EXTENT_BACK] *= settings.repair_shrink
        parameters[colliding, EXTENT_FRONT] *= settings.repair_shrink

        toward_middle = np.sign(0.5 - parameters[fragile, POSITION])
        parameters[fragile, POSITION] = np.clip(
            parameters[fragile, POSITION] + settings.repair_shift * toward_middle, 0.0, 1.0)
    else:
        return reject(f"still {'colliding' if colliding else 'fragile'} after "
                      f"{settings.max_repair_steps} repairs")

    contacts = interface_contacts(boundaries.faces, is_inside)
    is_unique, reason, _ = verify_unique_coordinate_motion(contact_matrix(*contacts, num_parts), num_parts)

    return boundaries if is_unique else reject(f"Algorithm 1: {reason}")
