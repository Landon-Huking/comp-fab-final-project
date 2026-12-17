"""
CMA Slice: Blender operator that slices a mesh into a coordinate-motion assembly using the
cma design package (this folder). Registered by the add-on's __init__.py, next to main.py.

To slice into a coordinate-motion assembly, select one mesh, press F3 and search 'CMA Slice'.
Choose the number of pieces and each piece's disassembly direction, then wait for the optimization
(progress bar in the viewport, Esc cancels). A copy of the object is then cut into the pieces,
which are put in a new collection '<object> CMA Pieces'; the original is hidden.
Cutting: every design face is its own object with a Solidify modifier (the cut gap), and a Boolean
Difference with all of them as a collection operand subtracts them from the copy.
scipy (needed by cma) is bundled as wheels in .wheels/ and installed by Blender (blender_manifest.toml).
"""

import math
import threading
import traceback
from itertools import combinations

import bpy      # type: ignore
import bmesh    # type: ignore
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector  # type: ignore
from mathutils.bvhtree import BVHTree  # type: ignore

from ..main import remove_mesh_object
from collections import Counter

from dataclasses import fields

from .designer import DesignSettings, design_from_sphere, rejection_summary
from .realization import count_components
from .sphere import bounding_box_diagonal, center_of_mass_sphere, inside_test


def fill_holes(mesh):
    """Cap every open boundary loop of `mesh`. holes_fill skips some loops (22 edges of the
    Stanford bunny's base); triangle_fill closes what is left. Returns the edges filled."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        boundary = [edge for edge in bm.edges if edge.is_boundary]
        if not boundary:
            return 0
        bmesh.ops.holes_fill(bm, edges=boundary, sides=0)
        left = [edge for edge in bm.edges if edge.is_boundary]
        if left:
            bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=left)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
        mesh.update()
        return len(boundary)
    finally:
        bm.free()


def prep_for_slicing(obj):
    """
    Checks for and tries to fix 'bad' meshes and applies all modifiers.
    Returns True if non-manifold vertices were found and the mesh was remeshed.
    """

    # NOTE: 0.01 for both works of Suzanne but really hurts performance
    REMESH_VOXEL_SIZE   = 0.01
    DECIMATE_RATIO      = 0.01


    # Fill open holes first (e.g. the base of a scanned bunny): a voxel remesh of an open mesh
    # gives a hollow shell around the surface, which the decimate flattens to zero volume.
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="OBJECT")
    fill_holes(obj.data)

    # If non-manifold vertices are left, add remesh and decimate mods
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="VERT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.mesh.select_non_manifold()
    remeshed = bpy.context.edit_object.data.total_vert_sel > 0
    if remeshed:
        remesh = obj.modifiers.new(name="remesh", type="REMESH")
        # Scale with the mesh (in its own space) so unit/scale changes keep the resolution;
        # REMESH_VOXEL_SIZE is what a default Suzanne (local diagonal ~3.77) gets.
        diagonal = (Vector(obj.bound_box[6]) - Vector(obj.bound_box[0])).length
        remesh.voxel_size = max(diagonal, 1e-6) * (REMESH_VOXEL_SIZE / 3.77)
        decimate = obj.modifiers.new(name="decimate", type="DECIMATE")
        decimate.ratio = DECIMATE_RATIO


    # Apply modifiers top to bottom
    bpy.ops.object.mode_set(mode="OBJECT")
    for mod_name in obj.modifiers.keys():
        bpy.ops.object.modifier_apply(modifier=mod_name)
    return remeshed


MAX_CMA_PARTS = 8
CMA_CUT_GAP_MM = 0.5            # default Cut Gap: thickness of the solidified cutting surface (= clearance)
CMA_SMALL_PIECE_RATIO = 0.1     # pieces under this fraction of an average part (volume / K)
                                # are merged into the nearest large piece
CMA_CRUMB_RATIO = 1e-5          # pieces under this fraction of the total volume are Boolean
                                # debris (zero-volume fragments) and are deleted
# Smallest sane largest world dimension. The cut gap is sized in millimeters, so a model in
# the wrong units (e.g. meters read as millimeters) breaks the slicing.
CMA_MIN_SIZE_MM = 5.0
# Objects smaller than this are scaled up to it for the design and cut, then scaled back down
# (small models break the optimization, and 1 m still did), so every model is cut at 2 m or
# more. The cut gap is scaled too, so the final pieces keep the chosen Cut Gap.
CMA_WORKING_SIZE_MM = 2000.0
CMA_NAVIGATION_EVENTS = {
    'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'WHEELINMOUSE', 'WHEELOUTMOUSE',
    'TRACKPADPAN', 'TRACKPADZOOM', 'MOUSEROTATE', 'MOUSESMARTZOOM', 'MOUSEMOVE',
    'INBETWEEN_MOUSEMOVE',
}


class CmaCancelled(Exception):
    pass


def unit_problem(context, obj):
    """Describe why the scene units or object size are unsuitable for CMA Slice, or return None.
    Only reports the problem: the user fixes the units or scale themselves."""
    units = context.scene.unit_settings
    if units.system != 'METRIC':
        return (f"Scene units are {units.system.title()}, but CMA Slice needs metric units. "
                "Set Scene Properties > Units > Unit System to Metric (and rescale the model "
                "if needed), then run CMA Slice again.")
    size_mm = max(obj.dimensions) * units.scale_length * 1000
    if size_mm < CMA_MIN_SIZE_MM:
        return (f"{obj.name} is {size_mm:.4g} mm across, under the minimum of "
                f"{CMA_MIN_SIZE_MM:g} mm. Check Scene Properties > Units "
                "(Unit Scale, Length) and the object's scale, fix them, then run CMA Slice again.")
    return None


def cut_gap(context, gap_mm, scale=1.0):
    """`gap_mm` in world units, for an object temporarily scaled up by `scale`."""
    return gap_mm * 0.001 / context.scene.unit_settings.scale_length * scale


def working_scale(context, obj):
    """Factor that brings obj's largest dimension up to CMA_WORKING_SIZE_MM (1 if it is already larger)."""
    size_mm = max(obj.dimensions) * context.scene.unit_settings.scale_length * 1000
    return max(1.0, CMA_WORKING_SIZE_MM / size_mm) if size_mm > 0 else 1.0


def scale_about_origin(obj, factor, origin):
    """Scale obj's transform by `factor` about the world point `origin` (mesh data untouched)."""
    obj.matrix_world = (Matrix.Translation(origin) @ Matrix.Scale(factor, 4)
                        @ Matrix.Translation(-origin) @ obj.matrix_world)


def default_cma_directions(count):
    """Well spread unit directions for `count` parts."""
    if count == 2:
        directions = [(1, 0, 0), (-1, 0, 0)]
    elif count == 3:
        directions = [(math.cos(a), math.sin(a), 0) for a in (0, math.tau / 3, 2 * math.tau / 3)]
    elif count == 4:
        directions = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    elif count == 5:
        directions = [(0, 0, 1), (0, 0, -1)] + [(math.cos(a), math.sin(a), 0)
                                               for a in (0, math.tau / 3, 2 * math.tau / 3)]
    elif count == 6:
        directions = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    else:                                   # Fibonacci sphere
        directions = []
        for i in range(count):
            z = 1 - 2 * (i + 0.5) / count
            angle = i * math.pi * (3 - math.sqrt(5))
            directions.append((math.sqrt(1 - z * z) * math.cos(angle),
                               math.sqrt(1 - z * z) * math.sin(angle), z))
    return [tuple(Vector(d).normalized()) for d in directions]


def reset_cma_directions(self, _context):
    for index, direction in enumerate(default_cma_directions(self.part_count)):
        setattr(self, f"direction_{index}", direction)


def cma_direction_property(index):
    defaults = default_cma_directions(3) + default_cma_directions(MAX_CMA_PARTS)[3:]
    return bpy.props.FloatVectorProperty(
        name=f"Piece {index + 1}", size=3, subtype='XYZ', default=defaults[index],
        description=f"Direction piece {index + 1} slides out along (world space, normalized)",
    )


# The Advanced panel of the CMA Slice dialog: one operator property per DesignSettings field,
# grouped. (label, description, extra FloatProperty/IntProperty keywords). Lengths are in
# units of R, the radius of the reference sphere the mesh is normalized to.
DESIGN_SETTING_GROUPS = {
    "Contact faces": {
        "arc_resolution_degrees": ("Arc Resolution (°)", "Sampling step along the boundary arcs between parts", {"min": 0.1, "max": 10}),
        "arc_end_margin": ("Arc End Margin", "Fraction of each arc kept free at its ends", {"min": 0, "max": 0.49}),
        "offset_widths": ("Offset Widths (w0, w1)", "Inner and outer reach of each contact face, in R", {}),
        "max_extent": ("Max Extent (l_max)", "Largest reach of a contact face along its arc, in R", {"min": 0.01, "max": 2}),
        "min_faces_per_pair": ("Min Faces per Pair", "Contact faces each pair of parts starts with", {"min": 1, "max": 10}),
        "max_faces_per_pair": ("Max Faces per Pair (M)", "Most contact faces a pair of parts can get", {"min": 1, "max": 10}),
    },
    "Search": {
        "population_size": ("Population", "Differential evolution population size", {"min": 4, "max": 500}),
        "generations": ("Generations", "Most generations per differential evolution run", {"min": 1, "max": 5000}),
        "mutation": ("Mutation (F)", "Differential evolution mutation factor", {"min": 0, "max": 2}),
        "crossover": ("Crossover (CR)", "Differential evolution crossover rate", {"min": 0, "max": 1}),
        "seeds": ("Seeds", "Random seeds; one run each until enough candidates are found", {"min": 0}),
        "target_candidates": ("Target Candidates", "Stop searching once this many valid candidates are found", {"min": 1, "max": 500}),
        "patience": ("Patience", "Stop a run after this many generations without improvement", {"min": 1, "max": 5000}),
    },
    "Robustness": {
        "min_thickness": ("Min Thickness", "Thinnest allowed part section, in R", {"min": 0, "max": 1}),
        "min_dihedral_degrees": ("Min Angle (°)", "Sharpest allowed angle between neighbouring faces of a part", {"min": 0, "max": 90}),
        "max_repair_steps": ("Repair Steps", "Repairs tried on a colliding or fragile candidate before it is dropped", {"min": 0, "max": 100}),
        "repair_shrink": ("Repair Shrink", "Extent scale per repair of colliding faces", {"min": 0.05, "max": 1}),
        "repair_shift": ("Repair Shift", "Arc-position shift per repair of fragile faces", {"min": 0, "max": 0.5}),
        "extent_shrink_factor": ("l_max Shrink", "l_max is scaled by this when no candidate survives", {"min": 0.05, "max": 1}),
        "max_extent_retries": ("l_max Retries", "Retries with a smaller l_max", {"min": 0, "max": 20}),
    },
    "Part volumes": {
        "construction_max_offset": ("Max Strip Offset", "Strip offset the construction starts from, in R", {"min": 0.01, "max": 2}),
        "construction_min_offset": ("Min Strip Offset", "Smallest strip offset when strips collide, in R", {"min": 0.001, "max": 2}),
        "thin_edge_threshold": ("Thin Edge Threshold", "Closest an end strip may come to its junction-to-center line, in R", {"min": 0, "max": 1}),
        "outer_reach_factor": ("Outer Reach", "Outer faces are pushed out by this times the bounding box diagonal", {"min": 1, "max": 10}),
        "contact_clip_radius": ("Contact Clip Radius", "Without an inside test, contacts are kept in this ball (unused for meshes), in R", {"min": 0.1, "max": 5}),
    },
}


def design_setting_property(field):
    label, description, limits = next(group[field.name] for group in DESIGN_SETTING_GROUPS.values()
                                      if field.name in group)
    default = field.default
    if isinstance(default, tuple):
        kind = (bpy.props.IntVectorProperty if all(isinstance(v, int) for v in default)
                else bpy.props.FloatVectorProperty)
        return kind(name=label, description=description, default=default, size=len(default), **limits)
    if isinstance(default, int):
        return bpy.props.IntProperty(name=label, description=description, default=default, **limits)
    return bpy.props.FloatProperty(name=label, description=description, default=default, **limits)


def hard_copy(context, obj):
    """Non-linked copy of `obj` (modifiers kept), linked next to it."""
    copy = obj.copy()
    copy.data = obj.data.copy()
    copy.name = f"{obj.name} CMA"
    (obj.users_collection[0] if obj.users_collection else context.collection).objects.link(copy)
    return copy


def world_bmesh(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    return bm


def grown_face(face, margin):
    """The design face's corners (world space) pushed `margin` past its edges, or None if degenerate."""
    corners = [Vector(tuple(map(float, corner))) for corner in face.corners]
    normal = Vector((0.0, 0.0, 0.0))
    for a, b in zip(corners, corners[1:] + corners[:1]):      # Newell normal
        normal += a.cross(b)
    if normal.length < 1e-12:
        return None
    centroid = sum(corners, Vector()) / len(corners)
    return [c + (c - centroid).normalized() * margin if (c - centroid).length > 1e-12 else c
            for c in corners]


def cma_cutter(context, design, thickness):
    """
    A collection with one object per design face (world space), each solidified by
    `thickness` (Solidify modifier, centered on the face, rims filled). The faces are grown
    by `thickness` past their edges so neighbouring slabs overlap instead of leaving notches
    at shared edges. The Boolean unions the collection, so overlapping slabs never cancel;
    one solidified surface of all the faces does where it folds over itself, leaving uncut
    bridges between the pieces.
    """
    collection = bpy.data.collections.new("CMA Cutter")
    context.scene.collection.children.link(collection)
    for index, face in enumerate(design.faces):
        corners = grown_face(face, thickness)
        if corners is None:
            continue
        mesh = bpy.data.meshes.new(f"CMA Cut Face {index}")
        mesh.from_pydata(corners, [], [list(range(len(corners)))])
        mesh.update()
        obj = bpy.data.objects.new(mesh.name, mesh)
        obj.display_type = 'WIRE'
        collection.objects.link(obj)
        solidify = obj.modifiers.new(name="Kerf", type='SOLIDIFY')
        solidify.thickness = thickness
        solidify.offset = 0.0
        solidify.use_rim = True
        solidify.use_rim_only = False
    return collection


def remove_cutter(collection):
    for obj in list(collection.objects):
        remove_mesh_object(obj)
    bpy.data.collections.remove(collection)


def mesh_volume(obj):
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        return abs(bm.calc_volume())
    finally:
        bm.free()


def add_cma_boolean(context, target, design, gap):
    """Boolean modifier on `target` cutting out the design faces solidified by `gap`: (modifier, cutter)."""
    cutter = cma_cutter(context, design, gap)
    modifier = target.modifiers.new(name="CMA Slice", type='BOOLEAN')
    modifier.operation = 'DIFFERENCE'
    modifier.solver = 'MANIFOLD'          # the only solver that separates the pieces
    modifier.operand_type = 'COLLECTION'
    modifier.collection = cutter
    return modifier, cutter


def mesh_islands(bm):
    """Connected components (with faces) of a bmesh: list of (faces, volume)."""
    bm.verts.index_update()
    parent = list(range(len(bm.verts)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for edge in bm.edges:
        a, b = root(edge.verts[0].index), root(edge.verts[1].index)
        if a != b:
            parent[a] = b

    islands = {}
    for face in bm.faces:
        co = [vert.co for vert in face.verts]
        signed = sum(co[0].dot(co[k].cross(co[k + 1])) for k in range(1, len(co) - 1)) / 6
        faces, volume = islands.get(root(face.verts[0].index), ([], 0.0))
        faces.append(face)
        islands[root(face.verts[0].index)] = (faces, volume + signed)
    return [(faces, abs(volume)) for faces, volume in islands.values()]


def island_volumes(bm):
    """Volume of every connected component (with faces) of a bmesh."""
    return [volume for _, volume in mesh_islands(bm)]


def is_small_piece(volume, total_volume, part_count):
    return volume < CMA_SMALL_PIECE_RATIO * total_volume / part_count


def cma_large_piece_count(context, target, design, part_count, gap):
    """
    Connectivity check: the number of large pieces `target` would be cut into. Small
    pieces are not counted, they get merged into a large neighbour (cma_slice), so the
    design is connected when this equals the number of parts. Leaves `target` unchanged.
    """
    modifier, cutter = add_cma_boolean(context, target, design, gap)
    try:
        evaluated = target.evaluated_get(context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            volumes = island_volumes(bm)
        finally:
            bm.free()
            evaluated.to_mesh_clear()
    finally:
        target.modifiers.remove(modifier)
        remove_cutter(cutter)
    return sum(not is_small_piece(volume, sum(volumes), part_count) for volume in volumes)


def surface_distance(obj, tree):
    """Smallest distance from obj's vertices (world) to the surface in `tree` (world)."""
    distances = (tree.find_nearest(obj.matrix_world @ vert.co)[3] for vert in obj.data.vertices)
    return min((d for d in distances if d is not None), default=math.inf)


def bake_modifiers(context, obj):
    """Replace obj's mesh by its evaluated mesh and drop the modifiers."""
    depsgraph = context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                           depsgraph=depsgraph)
    old = obj.data
    obj.modifiers.clear()
    obj.data = mesh
    if old.users == 0:
        bpy.data.meshes.remove(old)


def add_boolean(obj, operation, operand):
    modifier = obj.modifiers.new(name=f"CMA {operation.title()}", type='BOOLEAN')
    modifier.operation = operation
    modifier.solver = 'MANIFOLD'
    modifier.object = operand
    return modifier


def grown_shell(context, obj, thickness):
    """
    Temporary object: the layer of about `thickness` just outside obj's surface. Offsets
    along vertex normals (not even offset), which would spike at the sharp edges of cuts.
    """
    shell = bpy.data.objects.new(f"{obj.name} Shell", obj.data.copy())
    shell.matrix_world = obj.matrix_world
    context.collection.objects.link(shell)
    solidify = shell.modifiers.new(name="Grow", type='SOLIDIFY')
    solidify.thickness = thickness
    solidify.offset = 1.0                         # along the normals: outward
    solidify.use_even_offset = False
    return shell


def grown_hull(context, obj, margin):
    """Temporary object: the convex hull of obj grown by at least `margin` (world space)."""
    reach = margin * math.sqrt(3)                 # octahedron offsets cover a ball of margin
    offsets = [Vector(axis) * reach for axis in
               ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    bm = bmesh.new()
    try:
        for vert in obj.data.vertices:
            point = obj.matrix_world @ vert.co
            for offset in offsets:
                bm.verts.new(point + offset)
        hull = bmesh.ops.convex_hull(bm, input=bm.verts[:])
        loose = {elem for elem in hull["geom_interior"] + hull["geom_unused"] if isinstance(elem, bmesh.types.BMVert)}
        bmesh.ops.delete(bm, geom=list(loose), context='VERTS')
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        mesh = bpy.data.meshes.new(f"{obj.name} Hull")
        bm.to_mesh(mesh)
    finally:
        bm.free()
    hull_object = bpy.data.objects.new(mesh.name, mesh)
    context.collection.objects.link(hull_object)
    return hull_object


def drop_crumbs(obj, ratio=1e-3):
    """Delete islands of obj under `ratio` of its largest island; returns the islands left."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        islands = mesh_islands(bm)
        largest = max((volume for _, volume in islands), default=0.0)
        crumbs = [face for faces, volume in islands if volume < ratio * largest for face in faces]
        if crumbs:
            verts = {vert for face in crumbs for vert in face.verts}
            bmesh.ops.delete(bm, geom=list(verts), context='VERTS')
            bm.to_mesh(obj.data)
            obj.data.update()
        return len(islands) - sum(volume < ratio * largest for _, volume in islands)
    finally:
        bm.free()


def fuse_piece(context, small, large, others, whole, gap):
    """
    Merge `small` into `large`, filling the cut between them. The bridge is the convex hull
    of `small` grown by 3 x gap, clipped to the uncut mesh `whole`, minus every other piece
    and a layer of `gap` around it (so the clearance to the other pieces stays).
    Returns True if `large` ends up as one connected piece.
    """
    temporary = []
    try:
        bridge = grown_hull(context, small, 3 * gap)
        temporary.append(bridge)
        add_boolean(bridge, 'INTERSECT', whole)
        for other in others:
            shell = grown_shell(context, other, gap)
            temporary.append(shell)
            add_boolean(bridge, 'DIFFERENCE', other)
            add_boolean(bridge, 'DIFFERENCE', shell)
        add_boolean(large, 'UNION', small)
        add_boolean(large, 'UNION', bridge)
        bake_modifiers(context, large)
    finally:
        for obj in temporary:
            remove_mesh_object(obj)
    remove_mesh_object(small)
    return drop_crumbs(large) == 1


def cma_slice(context, target, design, part_count, gap):
    """
    Boolean the solidified design faces out of `target` and separate the pieces. Pieces
    smaller than CMA_SMALL_PIECE_RATIO of an average part are merged into the nearest large
    piece (connectivity realization). Returns (pieces, merged count, merged but not fused).
    """
    whole = target.copy()
    whole.data = target.data.copy()
    context.collection.objects.link(whole)
    whole.hide_render = True
    try:
        modifier, cutter = add_cma_boolean(context, target, design, gap)
        try:
            for obj in context.selected_objects:
                obj.select_set(False)
            target.select_set(True)
            context.view_layer.objects.active = target
            if 'FINISHED' not in bpy.ops.object.modifier_apply(modifier=modifier.name):
                target.modifiers.remove(modifier)
                raise RuntimeError("Could not apply the CMA Boolean.")
        finally:
            remove_cutter(cutter)

        if not target.data.polygons:
            raise RuntimeError("The CMA Boolean removed the whole mesh.")

        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.separate(type='LOOSE')
        bpy.ops.object.mode_set(mode='OBJECT')

        base_name = target.name
        pieces = [obj for obj in context.view_layer.objects if obj.select_get()]
        volumes = {piece: mesh_volume(piece) for piece in pieces}
        total = sum(volumes.values())
        for piece in [piece for piece in pieces if volumes[piece] < CMA_CRUMB_RATIO * total]:
            pieces.remove(piece)
            remove_mesh_object(piece)
        large = [piece for piece in pieces if not is_small_piece(volumes[piece], total, part_count)]
        small = sorted((piece for piece in pieces if piece not in large), key=volumes.get)

        unfused = 0
        if large:
            waiting = list(small)
            for piece in small:
                waiting.remove(piece)
                nearest = None
                for candidate in large:
                    bm = world_bmesh(candidate)
                    try:
                        distance = surface_distance(piece, BVHTree.FromBMesh(bm))
                    finally:
                        bm.free()
                    if nearest is None or distance < nearest[0]:
                        nearest = (distance, candidate)
                others = [other for other in large if other is not nearest[1]] + waiting
                unfused += not fuse_piece(context, piece, nearest[1], others, whole, gap)
            pieces = large
    finally:
        remove_mesh_object(whole)

    pieces.sort(key=mesh_volume, reverse=True)
    for obj in context.selected_objects:
        obj.select_set(False)
    for index, piece in enumerate(pieces):
        piece.name = f"{base_name} {index + 1}"
        piece.select_set(True)
    context.view_layer.objects.active = pieces[0]
    return pieces, (len(small) if large else 0), unfused


def collect_pieces(context, pieces, original):
    """Move the pieces into a new collection inside the original's collection."""
    parent = original.users_collection[0] if original.users_collection else context.scene.collection
    collection = bpy.data.collections.new(f"{original.name} CMA Pieces")
    parent.children.link(collection)
    for piece in pieces:
        for owner in list(piece.users_collection):
            owner.objects.unlink(piece)
        collection.objects.link(piece)
    return collection


class CmaJob:
    """Runs the cma design on a worker thread; the modal operator polls it."""

    def __init__(self, bm, directions, check, settings=None):
        """check(design) -> bool runs the connectivity check; Blender's main thread only."""
        # The BVH trees copy the bmesh, so the worker never touches Blender data.
        center, radius = center_of_mass_sphere(bm)
        self.arguments = (center, radius, directions, bounding_box_diagonal(bm))
        self.is_inside = inside_test(bm, center, radius)
        self.fraction, self.message = 0.0, "Starting"
        self.result = self.error = None
        self.stats = Counter()                       # why the design failed, for the error message
        self.cancelled = self.done = False
        self.check = check
        self.settings = settings
        self.pending = None                          # candidate waiting for the main thread
        self.verdict = False
        self.verdict_ready = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def accept(self, design):
        """Connectivity check from the design: on the worker, hand it to the main thread."""
        if threading.current_thread() is threading.main_thread():
            return self.check(design)
        self.verdict_ready.clear()
        self.pending = design
        while not self.verdict_ready.wait(0.1):
            if self.cancelled:
                raise CmaCancelled()
        return self.verdict

    def answer_pending(self):
        """Main thread (modal timer): run the check the worker is waiting for, if any."""
        design, self.pending = self.pending, None
        if design is None:
            return
        try:
            self.verdict = bool(self.check(design))
        except Exception:
            traceback.print_exc()
            self.verdict = False
        self.verdict_ready.set()

    def progress(self, fraction, message):
        if self.cancelled:
            raise CmaCancelled()
        self.fraction, self.message = fraction, message

    def run(self):
        try:
            self.result = design_from_sphere(*self.arguments, settings=self.settings, is_inside=self.is_inside,
                                             progress=self.progress, accept=self.accept,
                                             stats=self.stats)
        except CmaCancelled:
            pass
        except Exception as error:
            traceback.print_exc()
            self.error = error
        finally:
            self.done = True


def wrap_text(text, width):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and blf.dimensions(0, trial)[0] > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line] if line else lines


class CmaOverlay:
    """Progress bar and Cancel button while the design is optimized."""
    width, height = 340, 150

    def __init__(self, window, area):
        self.window, self.area = window, area
        self.region = next(r for r in area.regions if r.type == 'WINDOW')
        self.scale = max(0.75, bpy.context.preferences.system.ui_scale)
        self.fraction, self.message = 0.0, ""
        self.shader = self.quad = None
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), 'WINDOW', 'POST_PIXEL')

    def origin(self):
        x = 64 * self.scale
        y = max(0, self.region.height - (self.height + 45) * self.scale)
        return x, y

    def text(self, x, y, label):
        ox, oy = self.origin()
        blf.position(0, ox + x * self.scale, oy + y * self.scale, 0)
        blf.draw(0, label)

    def box(self, x, y, w, h, color):
        ox, oy = self.origin()
        with gpu.matrix.push_pop():
            gpu.matrix.translate((ox + x * self.scale, oy + y * self.scale, 0))
            gpu.matrix.scale((w * self.scale, h * self.scale, 1))
            self.shader.bind()
            self.shader.uniform_float("color", (*color, 1))
            self.quad.draw(self.shader)

    def button(self, x, y, w, label, color):
        self.box(x, y, w, 24, color)
        offset = blf.dimensions(0, label)[0] / (2 * self.scale)
        self.text(x + w / 2 - offset, y + 7, label)

    def draw(self):
        if bpy.context.window != self.window or bpy.context.region != self.region:
            return
        if self.quad is None:
            self.shader = gpu.shader.from_builtin('UNIFORM_COLOR')
            self.quad = batch_for_shader(self.shader, 'TRIS',
                                         {"pos": [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]},
                                         indices=[(0, 1, 2), (0, 2, 3)])
        blf.size(0, max(9, round(13 * self.scale)))
        blf.color(0, 0.96, 0.96, 0.96, 1)
        control, accent = (0.14, 0.14, 0.14), (0.08, 0.24, 0.43)

        self.box(0, 0, self.width, self.height, (0.065, 0.065, 0.065))
        self.box(0, self.height - 30, self.width, 30, (0.10, 0.10, 0.10))
        self.text(12, self.height - 20, "CMA Slice: optimizing")
        self.box(12, 82, self.width - 24, 16, control)
        self.box(12, 82, (self.width - 24) * min(max(self.fraction, 0.0), 1.0), 16, accent)
        self.text(self.width / 2 - 14, 86, f"{self.fraction:4.0%}")
        for row, line in enumerate(wrap_text(self.message, (self.width - 24) * self.scale)[:2]):
            self.text(12, 62 - 16 * row, line)
        self.button(174, 12, 154, "Cancel (Esc)", control)

    def hit(self, event):
        """'CANCEL', 'PANEL' (click on the panel) or None."""
        ox, oy = self.origin()
        x = (event.mouse_x - self.region.x - ox) / self.scale
        y = (event.mouse_y - self.region.y - oy) / self.scale
        if not (0 <= x <= self.width and 0 <= y <= self.height):
            return None
        if 12 <= y <= 36 and 174 <= x <= 328:
            return 'CANCEL'
        return 'PANEL'

    def close(self):
        if self.handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, 'WINDOW')
            self.handle = None


active_cma_sessions = set()


@bpy.app.handlers.persistent
def close_cma_sessions(_scene=None):
    for operator in tuple(active_cma_sessions):
        try:
            operator.finish(bpy.context, keep_copy=False)
        except Exception:
            traceback.print_exc()
            active_cma_sessions.discard(operator)


class ObjectCmaSlice(bpy.types.Operator):
    """Slice the selected mesh into a coordinate-motion assembly (interlocking pieces that
    come apart in one coordinated motion)"""
    bl_idname = "object.cma_slice"
    bl_label = "CMA Slice"
    bl_options = {'UNDO'}

    part_count: bpy.props.IntProperty(
        name="Pieces", description="Number of pieces (resets the directions)",
        default=3, min=2, max=MAX_CMA_PARTS, update=reset_cma_directions,
    )
    direction_0: cma_direction_property(0)
    direction_1: cma_direction_property(1)
    direction_2: cma_direction_property(2)
    direction_3: cma_direction_property(3)
    direction_4: cma_direction_property(4)
    direction_5: cma_direction_property(5)
    direction_6: cma_direction_property(6)
    direction_7: cma_direction_property(7)
    cut_gap_mm: bpy.props.FloatProperty(
        name="Cut Gap (mm)", default=CMA_CUT_GAP_MM, min=0.01, soft_max=2.0, precision=2,
        description="Thickness of the material cut out between pieces, i.e. the clearance "
                    "between them in the print",
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return context.mode == 'OBJECT' and obj is not None and obj.type == 'MESH'

    def draw(self, _context):
        layout = self.layout
        layout.prop(self, "part_count")
        layout.label(text="Disassembly directions (world space):")
        for index in range(self.part_count):
            layout.prop(self, f"direction_{index}")
        layout.prop(self, "cut_gap_mm")
        header, body = layout.panel("cma_slice_advanced", default_closed=True)
        header.label(text="Advanced")
        if body is not None:
            body.label(text="Lengths are in units of the reference sphere radius R.")
            for group, settings in DESIGN_SETTING_GROUPS.items():
                box = body.box()
                box.label(text=group)
                column = box.column(align=True)
                for name in settings:
                    column.prop(self, name)

    def design_settings(self):
        values = {}
        for field in fields(DesignSettings):
            value = getattr(self, field.name)
            values[field.name] = tuple(value) if isinstance(field.default, tuple) else value
        if values["min_faces_per_pair"] > values["max_faces_per_pair"]:
            raise ValueError("Min Faces per Pair is larger than Max Faces per Pair.")
        if values["construction_min_offset"] > values["construction_max_offset"]:
            raise ValueError("Min Strip Offset is larger than Max Strip Offset.")
        return DesignSettings(**values)

    def directions(self):
        directions = [Vector(getattr(self, f"direction_{i}")) for i in range(self.part_count)]
        if any(d.length < 1e-6 for d in directions):
            raise ValueError("Every direction needs a nonzero length.")
        directions = [d.normalized() for d in directions]
        for (i, a), (j, b) in combinations(enumerate(directions), 2):
            if (a - b).length < 1e-3:
                raise ValueError(f"Pieces {i + 1} and {j + 1} have the same direction.")
        return [tuple(d) for d in directions]

    def target(self, context):
        obj = context.active_object
        if obj is None or obj.type != 'MESH' or not obj.select_get() or len(context.selected_objects) != 1:
            raise ValueError("Select a single mesh object to use CMA Slice.")
        return obj

    def invoke(self, context, event):
        try:
            obj = self.target(context)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        problem = unit_problem(context, obj)
        if problem:
            self.report({'WARNING'}, problem)
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self, width=320)

    def execute(self, context):
        self._copy = self._original = self._job = None
        self._overlay = self._timer = None
        try:
            directions = self.directions()
            self.design_settings()                    # validate before any work
            self._original = self.target(context)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        problem = unit_problem(context, self._original)
        if problem:
            self.report({'WARNING'}, problem)
            return {'CANCELLED'}

        # Work on a copy: the original is hidden and left untouched. Like Split, the copy's
        # modifiers are applied, and a non-manifold mesh is remeshed + decimated first (the
        # Boolean cut fails on non-manifold meshes).
        self._copy = hard_copy(context, self._original)
        for obj in context.selected_objects:
            obj.select_set(False)
        self._original.hide_set(True)
        # Small models are designed and cut at CMA_WORKING_SIZE_MM; slice() scales the pieces back.
        self._scale = working_scale(context, self._original)
        self._pivot = self._copy.matrix_world.translation.copy()
        scale_about_origin(self._copy, self._scale, self._pivot)
        gap = cut_gap(context, self.cut_gap_mm, self._scale)
        self._copy.select_set(True)
        context.view_layer.objects.active = self._copy
        try:
            self._remeshed = prep_for_slicing(self._copy)
        except RuntimeError as error:
            self.finish(context, keep_copy=False)
            self.report({'ERROR'}, f"Could not prepare the mesh for slicing: {error}")
            return {'CANCELLED'}

        copy, part_count = self._copy, self.part_count
        bm = world_bmesh(self._copy)
        # Connectivity can only be required of a mesh that is one piece to begin with.
        single_piece = count_components(bm) == 1

        def check(design):
            return not single_piece or cma_large_piece_count(bpy.context, copy, design, part_count, gap) == part_count

        try:
            job = CmaJob(bm, directions, check, self.design_settings())
        except (ValueError, RuntimeError) as error:
            self.finish(context, keep_copy=False)
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        finally:
            bm.free()

        area = context.area
        if area is None or area.type != 'VIEW_3D':
            area = next((a for a in context.window.screen.areas if a.type == 'VIEW_3D'), None) \
                if context.window else None
        if area is None or bpy.app.background:      # no 3D view: optimize in the foreground
            job.run()
            return self.slice(context, job)

        self._job = job
        self._area = area
        self._copy.display_type = 'WIRE'
        self._overlay = CmaOverlay(context.window, area)
        self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        active_cma_sessions.add(self)
        job.thread.start()
        return {'RUNNING_MODAL'}

    def redraw(self):
        for area in self._overlay.window.screen.areas if self._overlay else ():
            if area.type == 'VIEW_3D':
                area.tag_redraw()

    def modal(self, context, event):
        if self not in active_cma_sessions:                # closed by a file load
            return {'CANCELLED'}
        try:
            self._copy.name
        except ReferenceError:
            self.finish(context, keep_copy=False)
            return {'CANCELLED'}

        job = self._job
        if event.type == 'TIMER':
            job.answer_pending()
            self._overlay.fraction, self._overlay.message = job.fraction, job.message
            self.redraw()
            if job.done:
                return self.slice(context, job)
            return {'PASS_THROUGH'}

        action = self._overlay.hit(event) if event.type == 'LEFTMOUSE' and event.value == 'PRESS' else None
        if action == 'CANCEL' or (event.type == 'ESC' and event.value == 'PRESS'):
            self.finish(context, keep_copy=False)
            self.report({'INFO'}, "CMA Slice cancelled.")
            return {'CANCELLED'}
        if action == 'PANEL':
            return {'RUNNING_MODAL'}
        # Only view navigation reaches Blender while the operator runs.
        if (event.type in CMA_NAVIGATION_EVENTS or event.type.startswith(('NDOF', 'NUMPAD'))
                or (event.type == 'LEFTMOUSE' and event.alt)):
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}

    def slice(self, context, job):
        design = job.result
        if design is None:
            self.finish(context, keep_copy=False)
            self.report({'ERROR'}, f"CMA design failed: {job.error}" if job.error is not None else
                        "No valid coordinate-motion assembly found; try other directions or piece "
                        f"counts. ({rejection_summary(job.stats)})")
            return {'CANCELLED'}
        self.close_ui(context)
        self._copy.display_type = 'TEXTURED'
        try:
            pieces, merged, unfused = cma_slice(context, self._copy, design, self.part_count,
                                                cut_gap(context, self.cut_gap_mm, self._scale))
        except (ValueError, RuntimeError) as error:
            self.finish(context, keep_copy=False)
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        for piece in pieces:
            scale_about_origin(piece, 1 / self._scale, self._pivot)

        collection = collect_pieces(context, pieces, self._original)
        self.finish(context, keep_copy=True)
        counts = ", ".join(f"{i + 1}-{j + 1}: {n}" for (i, j), n in design.face_counts.items())
        message = (f"Sliced into {len(pieces)} piece(s) (expected {self.part_count})"
                   + (f", merged {merged} small piece(s) into their nearest neighbour" if merged else "")
                   + (f" ({unfused} could not be fused and stay loose inside it)" if unfused else "")
                   + ("; the mesh was non-manifold, so it was remeshed and decimated first"
                      if self._remeshed else "")
                   + (f"; the model was scaled up {self._scale:.3g}x for slicing and back down after"
                      if self._scale != 1 else "")
                   + f"; contact faces per pair {counts}. Pieces are in collection '{collection.name}', "
                   "the original is hidden.")
        if len(pieces) != self.part_count or unfused:
            self.report({'WARNING'}, message)
        else:
            self.report({'INFO'}, message)
        return {'FINISHED'}

    def close_ui(self, context):
        if self._job is not None:
            self._job.cancelled = True                     # the worker stops at its next report
        if self._overlay is not None:
            self._overlay.close()
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if getattr(self, "_area", None) is not None:
            self._area.header_text_set(None)
        self.redraw()
        self._overlay = None
        active_cma_sessions.discard(self)

    def finish(self, context, keep_copy):
        self.close_ui(context)
        if keep_copy:
            self._copy = self._original = None
            return
        try:
            if self._copy is not None:
                remove_mesh_object(self._copy)
            if self._original is not None:
                self._original.hide_set(False)
                self._original.select_set(True)
                context.view_layer.objects.active = self._original
        except ReferenceError:
            pass
        self._copy = self._original = None

    def cancel(self, context):
        self.finish(context, keep_copy=False)


def menu_func(self, context):
    row = self.layout.row()
    row.operator_context = 'INVOKE_DEFAULT'
    row.operator(ObjectCmaSlice.bl_idname)


def register():
    for field in fields(DesignSettings):
        ObjectCmaSlice.__annotations__[field.name] = design_setting_property(field)
    bpy.utils.register_class(ObjectCmaSlice)
    bpy.types.VIEW3D_MT_object.append(menu_func)
    bpy.app.handlers.load_pre.append(close_cma_sessions)


def unregister():
    close_cma_sessions()
    bpy.app.handlers.load_pre.remove(close_cma_sessions)
    bpy.types.VIEW3D_MT_object.remove(menu_func)
    bpy.utils.unregister_class(ObjectCmaSlice)
