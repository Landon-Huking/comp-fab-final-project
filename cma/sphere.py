"""
Reference sphere. center_of_mass_sphere (used) centers it at the center of mass;
fit_reference_sphere is the paper's approximately maximal inscribed sphere (Sec. 5.1).
This is the only module that needs Blender (mathutils).
"""

import numpy as np
from mathutils import Vector                 # type: ignore
from mathutils.bvhtree import BVHTree        # type: ignore


def inscribed_radius(tree, point):
    """Distance from `point` to the surface if the point is inside the mesh, else 0."""
    location, normal, _, distance = tree.find_nearest(Vector(point))
    if location is None:
        return 0.0

    is_inside = (Vector(point) - location).dot(normal) < 0.0
    return distance if is_inside else 0.0


def fit_reference_sphere(bm, grid_resolution=12, refinement_steps=60):
    """
    Grid search for the interior point farthest from the surface, refined by a pattern
    search with shrinking steps. Returns (center, radius) in the bmesh's coordinates.
    """
    tree = BVHTree.FromBMesh(bm)
    coordinates = np.array([vert.co[:] for vert in bm.verts])
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)

    axes = [np.linspace(low[d], high[d], grid_resolution) for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    radii = [inscribed_radius(tree, point) for point in grid]
    center, radius = grid[int(np.argmax(radii))], max(radii)

    step = np.linalg.norm(high - low) / grid_resolution
    moves = np.vstack([np.eye(3), -np.eye(3)])

    for _ in range(refinement_steps):
        neighbors = center + step * moves
        neighbor_radii = [inscribed_radius(tree, point) for point in neighbors]
        best = int(np.argmax(neighbor_radii))

        if neighbor_radii[best] > radius:
            center, radius = neighbors[best], neighbor_radii[best]
        else:
            step *= 0.5

    if radius <= 0.0:
        raise ValueError("Could not fit a sphere inside the mesh (is it closed?)")

    return center, radius


def center_of_mass_sphere(bm):
    """
    Reference sphere centered at the mesh's center of mass (uniform density). The radius is
    the distance to the nearest surface when the center lies inside the mesh, otherwise
    (e.g. the hole of a torus) the area-weighted mean distance from the center to the
    surface, so the contact faces on the sphere land in the material.
    Returns (center, radius) in the bmesh's coordinates.
    """
    triangles = np.array([[loop.vert.co[:] for loop in triangle] for triangle in bm.calc_loop_triangles()])
    if len(triangles) == 0:
        raise ValueError("The mesh has no faces.")
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]

    signed_volumes = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0     # tetrahedra with the origin
    volume = signed_volumes.sum()
    if abs(volume) < 1e-12:
        raise ValueError("The mesh encloses no volume (is it closed?)")
    center = (signed_volumes[:, None] * (a + b + c) / 4.0).sum(axis=0) / volume

    tree = BVHTree.FromBMesh(bm)
    radius = inscribed_radius(tree, center)
    if radius <= 0.0:
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2.0
        distances = np.linalg.norm((a + b + c) / 3.0 - center, axis=1)
        radius = float((areas * distances).sum() / areas.sum())
    return center, radius


def inside_test(bm, center, radius):
    """
    is_inside(points) -> bool mask for points in normalized coordinates
    (x = (x_world - center) / radius): True where the point lies inside the mesh.
    """
    tree = BVHTree.FromBMesh(bm)

    def is_inside(points):
        world = np.asarray(center) + radius * np.asarray(points)
        return np.array([inscribed_radius(tree, point) > 0.0 for point in world], dtype=bool)

    return is_inside


def bounding_box_diagonal(bm):
    coordinates = np.array([vert.co[:] for vert in bm.verts])
    return float(np.linalg.norm(coordinates.max(axis=0) - coordinates.min(axis=0)))
