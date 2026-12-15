bl_info = {
    "name": "Computational Fabrication Model Slicing Project",
    "blender": (2, 80, 0),
    "category": "Object",
}

import math
import struct
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path, PureWindowsPath

# The type warnings just shut intellisense up...
import bpy      # type: ignore
import bmesh    # type: ignore
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector, geometry  # type: ignore
 

"""
Select a mesh and run Split (F3 or F in Object Mode). Choose a local axis and a
signed offset in millimeters from the center of the mesh bounds. The orange outline
shows the cut. Confirm to place the capped pieces above the original, or Esc to cancel.

After splitting, select two pieces with touching planar faces in Object Mode.
Press F3 and search 'Place Pins', then set the count, diameter and depth in the floating panel.
Diameter, depth and fit tolerance are in millimeters. Starting sizes are calculated
from the selected parts. Tolerance is hole diameter minus pin diameter.
Pan, orbit or zoom to inspect the orange pins. Press Enter to apply or Esc to cancel.
The command adds pins and matching holes directly to the selected parts.

Select the finished parts and use File > Export > Selected Parts as STLs.
Choose a folder to write one millimeter STL per mesh, centered independently.


Notes:
- Currently the check for 'bad' meshes is counting # of non-manafold vertices but 
I'm not sure if that covers all cases. Also maybe we could also pass it through limited 
dissolve because decimate looks like shit

- Not really sure what a good convention for switching between blender modes (i.e. OBJECT and EDIT)
e.g. where to switch, should we force the user to switch so that it only works in one mode, should we
return back to the mode the user was on when they called it... idk. So for now I just switch modes as 
needed

Todo:
- Boolean slicing
- Connectivity graph
- Separate into separate objects and place them on bed  
- Adding joints to connected faces
- UI for everything 
"""


SPLIT_AXES = {"X": "X", "Y": "Y", "Z": "Z", "ALL": "All axes"}


def prepared_split_mesh(context, source):
    """Bake the modifier stack once so the outline and final caps use the same mesh."""
    with ExitStack() as cleanup:
        base = bmesh.new()
        cleanup.callback(base.free)
        base.from_mesh(source.data)
        needs_repair = (any(not v.is_manifold for v in base.verts)
                        or any(not e.is_contiguous for e in base.edges))
        evaluated_source = source
        if needs_repair:
            evaluated_source = source.copy()
            cleanup.callback(bpy.data.objects.remove, evaluated_source, do_unlink=True)
            context.collection.objects.link(evaluated_source)
            remesh = evaluated_source.modifiers.new(name="remesh", type='REMESH')
            remesh.voxel_size = 0.01
            decimate = evaluated_source.modifiers.new(name="decimate", type='DECIMATE')
            decimate.ratio = 0.01
        depsgraph = context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(evaluated_source.evaluated_get(depsgraph),
                                               preserve_all_data_layers=True, depsgraph=depsgraph)


def bisect_at_plane(bm, plane, **options):
    point, normal, tolerance = plane
    result = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
                                    plane_co=point, plane_no=normal, dist=tolerance, **options)
    return [e for e in result["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]


class SplitGeometry:
    def __init__(self, context, source):
        self.source = source
        self.mm = 0.001 / context.scene.unit_settings.scale_length
        self.mesh = prepared_split_mesh(context, source)
        try:
            if not self.mesh.polygons:
                raise ValueError("Select a mesh with faces.")
            self.bounds = [(min(v.co[i] for v in self.mesh.vertices), max(v.co[i] for v in self.mesh.vertices))
                           for i in range(3)]
            self.matrix = source.matrix_world.copy()
            self.normal_matrix = self.matrix.to_3x3().inverted().transposed()
        except Exception:
            self.close()
            raise

    def close(self):
        bpy.data.meshes.remove(self.mesh)

    def planes(self, axis, offset_mm):
        planes = []
        for name in ("XYZ" if axis == 'ALL' else axis):
            i = "XYZ".index(name)
            lo, hi = self.bounds[i]
            normal = Vector((0, 0, 0))
            normal[i] = 1
            point = normal * ((lo + hi) / 2 + offset_mm * self.mm * (self.normal_matrix @ normal).length)
            tolerance = (hi - lo) * 1e-6
            if not lo + tolerance < point[i] < hi - tolerance:
                raise ValueError(f"{name} cut misses the mesh interior.")
            planes.append((point, normal, tolerance))
        return planes

    def outline(self, planes):
        verts = []
        for plane in planes:
            point, normal, tolerance = plane
            bm = bmesh.new()
            try:
                bm.from_mesh(self.mesh)
                before = len(verts)
                for edge in bisect_at_plane(bm, plane):
                    # Ignore coplanar/tangent outlines. Include existing mesh edges
                    # when their incident faces lie on opposite sides of the cut.
                    distances = [(v.co - point).dot(normal) for f in edge.link_faces for v in f.verts]
                    if distances and min(distances) < -tolerance and max(distances) > tolerance:
                        verts.extend(self.matrix @ v.co for v in edge.verts)
                if len(verts) == before:
                    raise ValueError("Plane misses the mesh surface.")
            finally:
                bm.free()
        return verts, [(i, i + 1) for i in range(0, len(verts), 2)]

    def apply(self, context, planes):
        # Cut the copy before linking it, so a failed bisect leaves the source alone.
        obj = self.source.copy()
        obj.data = self.mesh.copy()
        try:
            obj.modifiers.clear()
            for plane in planes:
                with ExitStack() as cleanup:
                    first = bmesh.new()
                    cleanup.callback(first.free)
                    first.from_mesh(obj.data)
                    second = first.copy()
                    cleanup.callback(second.free)
                    for half, outer in ((first, True), (second, False)):
                        edges = bisect_at_plane(half, plane, clear_outer=outer, clear_inner=not outer)
                        bmesh.ops.holes_fill(half, edges=[e for e in edges if e.is_boundary], sides=0)
                    first.to_mesh(obj.data)
                    second.from_mesh(obj.data)
                    second.to_mesh(obj.data)
            obj.data.update()
            context.collection.objects.link(obj)
            obj.location.z += self.source.dimensions.z * 1.5
            self.source.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode='EDIT')
            try:
                bpy.ops.mesh.separate(type='LOOSE')
            finally:
                bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            remove_mesh_object(obj)
            self.source.select_set(True)
            context.view_layer.objects.active = self.source
            raise
        
        
# Default clearance is a fraction of the fitted pin diameter. Embed and cutter overlap
# are fractions of the protruding length, including when thickness limits it.
PIN_SPACING_RATIO = 0.35
EDGE_MARGIN_RATIO = 0.02
DEFAULT_FIT_TOLERANCE_PERCENT = 2.0
# 3DChimera, "3D Printing Tolerances & Fits". Use the listed millimeter gaps
# as hole diameter minus pin diameter, retaining their precision for geometry.
FIT_PRESETS = {
    "PRESS": ("Press Fit", 0.0),
    "TIGHT": ("Tight Fit", 0.127),
    "NORMAL": ("Normal Fit", 0.254),
    "LOOSE": ("Loose Fit", 0.508),
    "CUSTOM": ("Custom", None),
}
PIN_EMBED_RATIO = 1 / 12
BOOLEAN_OVERLAP_RATIO = 1 / 30
FACE_TOLERANCE_RATIO = 0.0001
MAX_TARGET_DEPTH_FRACTION = 0.45
CYLINDER_VERTICES = 48


def average_point(points):
    return sum(points, Vector((0, 0, 0))) / len(points)


def face_axes(vertices, normal):
    """Orient the layout along the principal directions of the mating face."""
    origin = average_point(vertices)
    axis = Vector((1, 0, 0)) if abs(normal.x) < 0.9 else Vector((0, 1, 0))
    u = (axis - normal * axis.dot(normal)).normalized()
    v = normal.cross(u).normalized()
    offsets = [point - origin for point in vertices]
    projected = [(p.dot(u), p.dot(v)) for p in offsets]
    angle = 0.5 * math.atan2(
        2 * sum(x * y for x, y in projected),
        sum(x * x - y * y for x, y in projected),
    )
    axis_x = (u * math.cos(angle) + v * math.sin(angle)).normalized()
    return origin, axis_x, normal.cross(axis_x).normalized()


def face_hull(vertices, origin, axis_x, axis_y):
    offsets = (point - origin for point in vertices)
    points = [Vector((p.dot(axis_x), p.dot(axis_y))) for p in offsets]
    hull = [points[i] for i in geometry.convex_hull_2d(points)]
    signed_area = sum(hull[i - 1].cross(p) for i, p in enumerate(hull)) / 2
    if signed_area < 0:
        hull.reverse()
    return hull, abs(signed_area)


def planar_surfaces(obj, tolerance):
    """Group coplanar polygons so triangulated caps can form one mating face."""
    normal_matrix = obj.matrix_world.to_3x3().inverted().transposed()
    vertices = [obj.matrix_world @ vertex.co for vertex in obj.data.vertices]
    surfaces = []
    for poly in obj.data.polygons:
        normal = (normal_matrix @ poly.normal).normalized()
        offset = normal.dot(vertices[poly.vertices[0]])
        for surface in surfaces:
            if (normal.dot(surface["normal"]) >= 0.999
                    and abs(offset - surface["offset"]) <= tolerance):
                break
        else:
            surface = {"normal": normal, "offset": offset, "indices": set()}
            surfaces.append(surface)
        surface["indices"].update(poly.vertices)

    for surface in surfaces:
        # Split caps can contain duplicate vertices at the same coordinates.
        coords = dict.fromkeys(tuple(vertices[i]) for i in sorted(surface["indices"]))
        points = [Vector(co) for co in coords]
        if len(points) < 3 or not surface["normal"].length_squared:
            continue
        axes = face_axes(points, surface["normal"])
        hull, area = face_hull(points, *axes)
        if area > 0:
            yield dict(surface, vertices=points, axes=axes, hull=hull, area=area)


def find_mating_surfaces(first, second, tolerance):
    other_surfaces = list(planar_surfaces(second, tolerance))
    best_pair = None
    best_area = 0
    for a in planar_surfaces(first, tolerance):
        for b in other_surfaces:
            if a["normal"].dot(b["normal"]) > -0.999:
                continue
            delta = b["axes"][0] - a["axes"][0]
            if abs(delta.dot(a["normal"])) > tolerance:
                continue
            area = min(a["area"], b["area"])
            if area > best_area:
                best_area = area
                best_pair = (a, b)
    if best_pair is None:
        raise ValueError("Select parts with touching, opposing planar faces.")
    return best_pair


def signed_edge_clearance(point, hull):
    """Smallest inward distance to a convex hull edge, negative outside."""
    distances = []
    for i, end in enumerate(hull):
        start = hull[i - 1]
        edge = end - start
        if edge.length_squared:
            distances.append(edge.cross(point - start) / edge.length)
    return min(distances)


def pin_layout(reference, target, pin_count):
    origin, axis_x, axis_y = reference["axes"]
    hull = reference["hull"]
    target_hull, _ = face_hull(target["vertices"], origin, axis_x, axis_y)

    xmin, xmax = min(p.x for p in hull), max(p.x for p in hull)
    ymin, ymax = min(p.y for p in hull), max(p.y for p in hull)
    width, height = xmax - xmin, ymax - ymin
    face_size = min(width, height)
    margin = face_size * EDGE_MARGIN_RATIO
    center = sum(hull, Vector((0, 0))) / len(hull)
    # Center each row, including shorter rows when the count does not fill a rectangle.
    columns = max(2, round(math.sqrt(pin_count)))
    rows = math.ceil(pin_count / columns)
    per_row, extra = divmod(pin_count, rows)
    grid = []
    for row in range(rows):
        count = per_row + (row < extra)
        y = 0.5 + 0.40 * (row - (rows - 1) / 2) / max(1, rows - 1)
        for column in range(count):
            x = 0.5 + 0.30 * (column - (count - 1) / 2) / max(1, columns - 1)
            grid.append(Vector((xmin + width * x, ymin + height * y)))

    for step in range(100):
        positions = [center.lerp(p, 1 - step / 100) for p in grid]
        clearance = min(signed_edge_clearance(p, boundary)
                        for p in positions for boundary in (hull, target_hull))
        if clearance <= margin:
            continue
        spacing = min(((a - b).length for a, b in combinations(positions, 2)), default=math.inf)
        # Both the pin and its socket must fit, including when the socket is undersized.
        max_diameter = min(2 * (clearance - margin), spacing / (1 + PIN_SPACING_RATIO))
        if max_diameter > 0:
            world_positions = [origin + axis_x * p.x + axis_y * p.y for p in positions]
            return world_positions, max_diameter
    raise ValueError(f"The face cannot fit {pin_count} pins.")


@contextmanager
def edit_part_mesh(obj):
    """Isolate linked mesh users and restore the original data if placement fails."""
    original = obj.data
    working = original.copy()
    try:
        obj.data = working
        yield
    except Exception:
        if obj.data == working:
            obj.data = original
        bpy.data.meshes.remove(working)
        raise
    if original.users == 0:
        name = original.name
        bpy.data.meshes.remove(original)
        working.name = name


def add_cylinders(mesh, positions, direction, radius, depth, world_to_local):
    """Append parallel cylinders in the destination mesh's coordinates."""
    rotation = direction.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    # Blender 2.x named these radius parameters diameter1 and diameter2.
    sizes = ({"diameter1": radius, "diameter2": radius}
             if bpy.app.version < (3, 0, 0) else {"radius1": radius, "radius2": radius})
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        for center in positions:
            transform = world_to_local @ Matrix.Translation(center) @ rotation
            result = bmesh.ops.create_cone(
                bm, cap_ends=True, segments=CYLINDER_VERTICES,
                depth=depth, matrix=transform, **sizes,
            )
            if transform.is_negative:
                faces = {face for vert in result["verts"] for face in vert.link_faces}
                bmesh.ops.reverse_faces(bm, faces=list(faces))
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()


def remove_mesh_object(obj):
    mesh = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def cut_pin_holes(context, target, centers, direction, radius, depth):
    cutter_mesh = bpy.data.meshes.new("Pin Hole Cutters")
    cutter = bpy.data.objects.new("Pin Hole Cutters", cutter_mesh)
    try:
        context.collection.objects.link(cutter)
        add_cylinders(cutter_mesh, centers, direction, radius, depth, Matrix.Identity(4))
        modifier = target.modifiers.new(name="Pin Holes", type='BOOLEAN')
        try:
            modifier.operation = 'DIFFERENCE'
            if hasattr(modifier, "solver"):
                modifier.solver = 'EXACT'
            modifier.object = cutter
            context.view_layer.objects.active = target
            if 'FINISHED' not in bpy.ops.object.modifier_apply(modifier=modifier.name):
                raise RuntimeError("Could not apply the pin hole Boolean.")
        except Exception:
            target.modifiers.remove(modifier)
            raise
    finally:
        remove_mesh_object(cutter)


@dataclass
class PinPlacement:
    pin_centers: list
    hole_centers: list
    pin_radius: float
    hole_radius: float
    pin_depth: float
    hole_depth: float
    protrusion: float


class PinJoint:
    def __init__(self, context):
        selected = list(context.selected_objects)
        if len(selected) != 2 or any(obj.type != 'MESH' for obj in selected):
            raise ValueError("Select exactly two mesh objects.")
        context.view_layer.update()
        self.mm = 0.001 / context.scene.unit_settings.scale_length
        pin_obj, hole_obj = selected
        # Farthest world-space corners give one span for the assembled pair.
        # This scales with unapplied object transforms and is invariant under rigid rotation.
        corners = [obj.matrix_world @ Vector(corner) for obj in selected for corner in obj.bound_box]
        self.span = max((a - b).length for a, b in combinations(corners, 2))
        if self.span <= 0:
            raise ValueError("The selected parts have no measurable size.")
        ref, target = find_mating_surfaces(pin_obj, hole_obj, self.span * FACE_TOLERANCE_RATIO)
        if target["area"] < ref["area"]:
            ref, target = target, ref
            pin_obj, hole_obj = hole_obj, pin_obj
        self.pin_obj, self.hole_obj = pin_obj, hole_obj
        self.reference, self.target = ref, target
        self.direction = ref["normal"]
        target_center = target["axes"][0]
        self.gap = (target_center - ref["axes"][0]).dot(self.direction)
        thickness = max((hole_obj.matrix_world @ v.co - target_center).dot(self.direction)
                        for v in hole_obj.data.vertices)
        if thickness <= 0:
            raise ValueError("Check the orientation of the target mating face.")
        self.max_depth = thickness * MAX_TARGET_DEPTH_FRACTION
        self.layouts = {}

    def face_layout(self, count):
        if count not in self.layouts:
            self.layouts[count] = pin_layout(self.reference, self.target, count)
        return self.layouts[count]

    def layout(self, count, diameter_mm, depth_mm, tolerance_mm):
        positions, max_diameter = self.face_layout(count)
        clearance = tolerance_mm * self.mm
        pin_diameter = min(diameter_mm * self.mm, max_diameter - max(0, clearance))
        hole_diameter = pin_diameter + clearance
        if min(pin_diameter, hole_diameter) <= 0:
            raise ValueError("Fit leaves no room for a pin or hole.")
        length = min(depth_mm * self.mm, self.max_depth)
        embed = length * PIN_EMBED_RATIO
        return PinPlacement(
            pin_centers=[p + self.direction * ((length - embed) / 2) for p in positions],
            hole_centers=[p + self.direction * (self.gap + length / 2) for p in positions],
            pin_radius=pin_diameter / 2, hole_radius=hole_diameter / 2,
            pin_depth=length + embed, hole_depth=length * (1 + 2 * BOOLEAN_OVERLAP_RATIO),
            protrusion=length,
        )


def pin_wireframe(placement, direction):
    rotation = direction.to_track_quat('Z', 'Y')
    ring = []
    for i in range(CYLINDER_VERTICES):
        angle = math.tau * i / CYLINDER_VERTICES
        ring.append(rotation @ Vector((math.cos(angle), math.sin(angle), 0)) * placement.pin_radius)
    vertices, edges = [], []
    half_depth = direction * (placement.pin_depth / 2)
    for center in placement.pin_centers:
        base = len(vertices)
        for end in (center - half_depth, center + half_depth):
            start = len(vertices)
            vertices.extend(end + offset for offset in ring)
            edges.extend((start + i, start + (i + 1) % len(ring)) for i in range(len(ring)))
        edges.extend((base + i, base + len(ring) + i) for i in range(0, len(ring), len(ring) // 4))
    return vertices, edges


@contextmanager
def draw_through_meshes():
    if hasattr(gpu, "state") and hasattr(gpu.state, "depth_test_get"):
        previous = gpu.state.depth_test_get()
        gpu.state.depth_test_set('NONE')
        try:
            yield
        finally:
            gpu.state.depth_test_set(previous)
    else:
        import bgl  # Older Blender versions expose depth testing through OpenGL.
        previous = bgl.glIsEnabled(bgl.GL_DEPTH_TEST)
        bgl.glDisable(bgl.GL_DEPTH_TEST)
        try:
            yield
        finally:
            if previous:
                bgl.glEnable(bgl.GL_DEPTH_TEST)


class FloatingControls:
    """Floating controls in region coordinates. Only panel interactions consume input."""
    width = 248

    def __init__(self, context, preview):
        self.preview = preview
        self.region = (context.region if context.region.type == 'WINDOW' else
                       next(r for r in context.area.regions if r.type == 'WINDOW'))
        self.scale = max(0.75, context.preferences.system.ui_scale)
        self.x = 64 * self.scale
        self.y = self.region.height - (self.height + 45) * self.scale
        self.drag = self.editing = self.quad = None
        self.buffer = ""
        self.replace_text = False
        self.pressed = False
        self.menu_open = False
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), 'WINDOW', 'POST_PIXEL')

    def menu_options(self):
        # Open over the rest of the panel, even when it sits near a viewport edge.
        bottom = self.choice_y + 24 * len(self.choices)
        for key, label in self.choices.items():
            yield key, label, bottom
            bottom -= 24

    def clamp_position(self):
        self.x = max(0, min(self.x, self.region.width - self.width * self.scale))
        self.y = max(0, min(self.y, self.region.height - self.height * self.scale))

    def text(self, x, y, label, centered=False):
        if centered:
            x -= blf.dimensions(0, label)[0] / (2 * self.scale)
        blf.position(0, self.x + x * self.scale, self.y + y * self.scale, 0)
        blf.draw(0, label)

    def box(self, x, y, w, h, color):
        with gpu.matrix.push_pop():
            gpu.matrix.translate((self.x + x * self.scale, self.y + y * self.scale, 0))
            gpu.matrix.scale((w * self.scale, h * self.scale, 1))
            self.shader.bind()
            self.shader.uniform_float("color", (*color, 1))
            self.quad.draw(self.shader)

    def button(self, x, y, w, label, color):
        self.box(x, y, w, 24, color)
        self.text(x + w / 2, y + 7, label, centered=True)

    def field_value(self, prop):
        return getattr(self.preview.operator, prop)

    def field_text(self, prop):
        value = self.field_value(prop)
        return str(value) if prop == "pin_count" else f"{value:.2f}"

    def draw(self):
        if bpy.context.region != self.region or bpy.context.window != self.preview.window:
            return
        self.clamp_position()
        if self.quad is None:
            name = 'UNIFORM_COLOR' if bpy.app.version >= (4, 0, 0) else '3D_UNIFORM_COLOR'
            self.shader = gpu.shader.from_builtin(name)
            self.quad = batch_for_shader(self.shader, 'TRIS',
                                         {"pos": [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]},
                                         indices=[(0, 1, 2), (0, 2, 3)])
        size = max(9, round(13 * self.scale))
        if bpy.app.version < (4, 0, 0):
            blf.size(0, size, 72)
        else:
            blf.size(0, size)
        blf.color(0, 0.96, 0.96, 0.96, 1)
        control = (0.14, 0.14, 0.14)
        accent = (0.08, 0.24, 0.43)
        self.box(0, 0, self.width, self.height, (0.065, 0.065, 0.065))
        self.box(0, self.height - 33, self.width, 33, (0.10, 0.10, 0.10))
        self.text(12, self.height - 22, self.preview.error or self.title)
        for prop, label, y in self.rows():
            self.text(12, y + 7, label)
            if prop == self.choice_prop:
                display = self.choices[getattr(self.preview.operator, prop)]
                self.button(99, y, 137, display + "  ▾", control)
                continue
            self.button(99, y, 24, "−", control)
            editing = self.editing == prop
            display = self.buffer + "|" if editing else self.field_text(prop)
            self.button(125, y, 85, display, accent if editing else control)
            self.button(212, y, 24, "+", control)
        self.button(12, 8, 109, "OK", control if self.preview.error else accent)
        self.button(127, 8, 109, "Cancel", control)
        if self.menu_open:
            for key, label, bottom in self.menu_options():
                self.button(85, bottom, 151, label, accent if key == getattr(self.preview.operator, self.choice_prop) else control)

    def edit_key(self, event):
        if event.type in {'RET', 'NUMPAD_ENTER', 'TAB'}:
            self.editing = None
            return True
        char = event.ascii
        # Keypad events can arrive without text. Consume them in the field
        # before Blender treats them as viewport navigation shortcuts.
        if event.type in {'MINUS', 'NUMPAD_MINUS'} or char == '−':
            char = '-'
        elif not char and event.type.startswith('NUMPAD_'):
            key = event.type[len('NUMPAD_'):]
            char = '.' if key == 'PERIOD' else key
        if event.type == 'BACK_SPACE':
            self.buffer = "" if self.replace_text else self.buffer[:-1]
        elif char == "-" and self.editing in {"fit_tolerance_mm", "offset_mm"}:
            if self.replace_text:
                self.buffer = "-"
            elif self.buffer.startswith("-"):
                self.buffer = self.buffer[1:]
            else:
                self.buffer = "-" + self.buffer
        elif len(char) == 1 and (char in "0123456789" or (char == "." and self.editing != "pin_count")):
            value = ("" if self.replace_text else self.buffer) + char
            if len(value) > 10 or value.count(".") > 1 or len(value.partition(".")[2]) > 2:
                return True
            self.buffer = value
        else:
            return bool(event.ascii) or char == '-'
        self.replace_text = False
        if self.buffer not in {"", ".", "-", "-."}:
            op = self.preview.operator
            prop = op.properties.bl_rna.properties[self.editing]
            value = int(self.buffer) if self.editing == "pin_count" else float(self.buffer)
            setattr(op, self.editing, min(prop.hard_max, max(prop.hard_min, value)))
        return True

    def event(self, event):
        mx, my = event.mouse_x - self.region.x, event.mouse_y - self.region.y
        if self.menu_open and event.type in {'ESC', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            self.menu_open = False
            return 'HANDLED'
        if self.drag and event.type == 'MOUSEMOVE':
            self.x, self.y = mx - self.drag[0], my - self.drag[1]
            self.clamp_position()
            return 'HANDLED'
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and self.pressed:
            self.drag = None
            self.pressed = False
            return 'HANDLED'
        if self.editing and event.value == 'PRESS' and self.edit_key(event):
            return 'HANDLED'
        if event.type != 'LEFTMOUSE' or event.value != 'PRESS' or event.alt:
            return None
        x, y = (mx - self.x) / self.scale, (my - self.y) / self.scale
        self.editing = None
        if self.menu_open:
            self.menu_open = False
            self.pressed = True
            for key, _, bottom in self.menu_options():
                if 85 <= x <= 236 and bottom <= y < bottom + 24:
                    setattr(self.preview.operator, self.choice_prop, key)
                    break
            return 'HANDLED'
        if not (0 <= x <= self.width and 0 <= y <= self.height):
            return None
        self.pressed = True
        if y >= self.height - 33:
            self.drag = mx - self.x, my - self.y
        elif 8 <= y <= 32:
            if 12 <= x <= 121 and not self.preview.error:
                return 'APPLY'
            if 127 <= x <= 236:
                return 'CANCEL'
        for prop, _, bottom in self.rows():
            if bottom <= y <= bottom + 24:
                op = self.preview.operator
                if prop == self.choice_prop:
                    self.menu_open = 99 <= x <= 236
                    return 'HANDLED'
                if 125 <= x <= 210:
                    self.editing, self.buffer, self.replace_text = prop, self.field_text(prop), True
                elif 99 <= x <= 123 or 212 <= x <= 236:
                    step = 0.05 if prop == "fit_tolerance_mm" else 1
                    value = round(self.field_value(prop), 2)
                    setattr(op, prop, value + (step if x >= 212 else -step))
        return 'HANDLED'


class PinControls(FloatingControls):
    title = "Place Pins"
    choice_prop = "fit_preset"
    choices = {k: name if gap is None else f"{name}  {gap:.2f}" for k, (name, gap) in FIT_PRESETS.items()}
    fields = (("pin_count", "Pins", 131), ("pin_diameter_mm", "Pin Ø (mm)", 101),
              ("pin_depth_mm", "Depth (mm)", 71))

    @property
    def choice_y(self):
        return 71 if self.preview.operator.fit_preset == 'CUSTOM' else 41

    @property
    def height(self):
        return self.choice_y + 158

    def rows(self):
        offset = self.choice_y - 41
        for prop, label, y in self.fields:
            yield prop, label, y + offset
        yield "fit_preset", "Fit (mm)", self.choice_y
        if offset:
            yield "fit_tolerance_mm", "Custom (mm)", 41

    def field_value(self, prop):
        if not self.preview.error:
            if prop == "pin_diameter_mm":
                return self.preview.diameter_mm
            if prop == "pin_depth_mm":
                return self.preview.depth_mm
        return getattr(self.preview.operator, prop)


class SplitControls(FloatingControls):
    title = "Split"
    choice_prop = "axis"
    choices = SPLIT_AXES
    choice_y = 41
    height = 169

    def rows(self):
        return (("offset_mm", "Offset (mm)", 83), ("axis", "Local axis", self.choice_y))


class WirePreview:
    def __init__(self, context, operator):
        self.window = context.window
        self.operator = operator
        self.settings = self.wireframe = self.batch = self.shader = None
        self.error = ""
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), 'WINDOW', 'POST_VIEW')
        try:
            self.controls = self.controls_type(context, self)
        except Exception:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, 'WINDOW')
            raise
        active_previews.add(self)

    def redraw(self):
        for area in self.window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()

    def draw(self):
        if bpy.context.window != self.window:
            return
        self.update()
        if not self.wireframe:
            return
        if self.shader is None:
            name = 'UNIFORM_COLOR' if bpy.app.version >= (4, 0, 0) else '3D_UNIFORM_COLOR'
            self.shader = gpu.shader.from_builtin(name)
        if self.batch is None:
            coords, edges = self.wireframe
            self.batch = batch_for_shader(self.shader, 'LINES', {"pos": coords}, indices=edges)
        with draw_through_meshes():
            self.shader.bind()
            self.shader.uniform_float("color", (1.0, 0.42, 0.04, 1.0))
            self.batch.draw(self.shader)

    def close(self):
        if self.handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, 'WINDOW')
            bpy.types.SpaceView3D.draw_handler_remove(self.controls.handle, 'WINDOW')
            self.handle = None
            self.controls = None
            self.operator = None
            active_previews.discard(self)
            self.redraw()


class PinPreview(WirePreview):
    controls_type = PinControls

    def __init__(self, context, joint, operator):
        self.joint = joint
        self.targets = {joint.pin_obj, joint.hole_obj}
        super().__init__(context, operator)

    def update(self):
        settings = (self.operator.pin_count, self.operator.pin_diameter_mm,
                    self.operator.pin_depth_mm, self.operator.fit_clearance_mm())
        if self.settings == settings:
            return False
        self.settings = settings
        self.batch = self.wireframe = None
        self.error = ""
        try:
            placement = self.joint.layout(*settings)
            self.wireframe = pin_wireframe(placement, self.joint.direction)
            self.diameter_mm = 2 * placement.pin_radius / self.joint.mm
            self.depth_mm = placement.protrusion / self.joint.mm
        except (ValueError, RuntimeError) as error:
            self.error = str(error)
        self.redraw()
        return True


class SplitPreview(WirePreview):
    controls_type = SplitControls

    def __init__(self, context, geometry, operator):
        self.geometry = geometry
        self.targets = {geometry.source}
        self.source_ids = {geometry.source.as_pointer(), geometry.source.data.as_pointer()}
        self.source_changed = False
        super().__init__(context, operator)
        bpy.app.handlers.depsgraph_update_post.append(self.check_source)

    def check_source(self, scene, depsgraph):
        if any((u.is_updated_transform or u.is_updated_geometry) and u.id.original.as_pointer() in self.source_ids
               for u in depsgraph.updates):
            self.source_changed = True

    def update(self):
        settings = (self.operator.axis, self.operator.offset_mm)
        if self.settings == settings:
            return False
        self.settings = settings
        self.batch = self.wireframe = None
        self.error = ""
        try:
            self.wireframe = self.geometry.outline(self.geometry.planes(*settings))
        except ValueError as error:
            self.error = str(error)
        self.redraw()
        return True

    def close(self):
        if self.handle is not None:
            bpy.app.handlers.depsgraph_update_post.remove(self.check_source)
            super().close()
            self.geometry.close()


active_previews = set()


def window_preview(context):
    return next((p for p in active_previews if p.window == context.window), None)


@bpy.app.handlers.persistent
def close_previews(_scene=None):
    for preview in tuple(active_previews):
        preview.close()


class PreviewOperator:
    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D':
            self.report({'ERROR'}, f"Start {self.bl_label} in the 3D Viewport.")
            return {'CANCELLED'}
        if window_preview(context):
            self.report({'INFO'}, "Finish the open preview first.")
            return {'CANCELLED'}
        try:
            self._preview_mode = context.mode
            self._preview = self.make_preview(context)
            self._preview.update()
            context.window_manager.modal_handler_add(self)
        except (ValueError, RuntimeError) as error:
            self.cancel(context)
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        except Exception:
            self.cancel(context)
            raise
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        preview = self._preview
        if preview.handle is None:
            return {'CANCELLED'}
        if context.mode != self._preview_mode or set(context.selected_objects) != preview.targets:
            self.cancel(context)
            self.report({'INFO'}, "Preview closed because the selection or mode changed.")
            return {'CANCELLED'}
        if event.type == 'ESC' and event.value == 'PRESS' and not preview.controls.menu_open:
            self.cancel(context)
            return {'CANCELLED'}
        action = preview.controls.event(event)
        if action == 'HANDLED':
            preview.update()
            preview.redraw()
            return {'RUNNING_MODAL'}
        if action == 'CANCEL':
            self.cancel(context)
            return {'CANCELLED'}
        if action == 'APPLY' or (event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS'):
            if preview.error:
                return {'RUNNING_MODAL'}
            return self.execute(context)
        preview.update()
        return {'PASS_THROUGH'}

    def cancel(self, context):
        preview = getattr(self, "_preview", None)
        if preview:
            preview.close()
            self._preview = None


class ObjectSplit(PreviewOperator, bpy.types.Operator):
    """Preview a cut and split a copy of the selected mesh into capped parts"""
    bl_idname = "object.split"
    bl_label = "Split"
    bl_options = {'REGISTER', 'UNDO'}

    axis: bpy.props.EnumProperty(name="Local Axis", items=[(k, v, "") for k, v in SPLIT_AXES.items()],
                                 default='ALL', options={'SKIP_SAVE'})
    offset_mm: bpy.props.FloatProperty(name="Offset (mm)", precision=2, options={'SKIP_SAVE'},
                                       description="Signed distance from the center of the mesh bounds")

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH'}

    def prepare(self, context):
        obj = context.active_object
        if obj is None or obj.type != 'MESH' or list(context.selected_objects) != [obj]:
            raise ValueError("Select one mesh to split.")
        if context.mode == 'EDIT_MESH':
            obj.update_from_editmode()
        context.view_layer.update()
        return SplitGeometry(context, obj)

    def make_preview(self, context):
        # Interactive cuts start on X. Existing scripts calling split() still cut all axes.
        if not self.properties.is_property_set("axis"):
            self.axis = 'X'
        geometry = self.prepare(context)
        try:
            return SplitPreview(context, geometry, self)
        except Exception:
            geometry.close()
            raise

    def modal(self, context, event):
        if self._preview.source_changed:
            self.cancel(context)
            self.report({'INFO'}, "Mesh changed. Start Split again to preview its new shape.")
            return {'CANCELLED'}
        return super().modal(context, event)

    def execute(self, context):
        preview = getattr(self, "_preview", None)
        geometry = None
        try:
            geometry = preview.geometry if preview else self.prepare(context)
            planes = geometry.planes(self.axis, self.offset_mm)
            if preview is None:
                geometry.outline(planes)
            if context.mode == 'EDIT_MESH':
                bpy.ops.object.mode_set(mode='OBJECT')
            geometry.apply(context, planes)
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        finally:
            if preview:
                self.cancel(context)
            elif geometry:
                geometry.close()
        return {'FINISHED'}


class ObjectPlacePins(PreviewOperator, bpy.types.Operator):
    """Add alignment pins and matching holes to the two selected mesh parts"""
    bl_idname = "object.place_pins"
    bl_label = "Place Pins"
    bl_options = {'REGISTER', 'UNDO'}

    pin_count: bpy.props.IntProperty(
        name="Pin Count", description="Number of matching pins and holes",
        default=6, min=1, max=64,
    )
    pin_diameter_mm: bpy.props.FloatProperty(
        name="Pin Diameter (mm)", description="Pin diameter, limited by face edges and hole spacing",
        min=0.000001, precision=2, options={'SKIP_SAVE'},
    )
    pin_depth_mm: bpy.props.FloatProperty(
        name="Pin Depth (mm)", description="Protruding pin length, limited to 45% of the receiving part's thickness",
        min=0.000001, precision=2, options={'SKIP_SAVE'},
    )
    fit_preset: bpy.props.EnumProperty(
        name="Fit Type", default='NORMAL', options={'SKIP_SAVE'},
        items=[(key, label, "Enter the diametral clearance in mm" if gap is None else
                f"Hole diameter equals pin diameter plus {gap:g} mm") for key, (label, gap) in FIT_PRESETS.items()],
    )
    fit_tolerance_mm: bpy.props.FloatProperty(
        name="Fit Tolerance (mm)", description="Hole diameter minus pin diameter. Negative values create an interference fit",
        precision=2, options={'SKIP_SAVE'},
    )
    # Legacy Python keywords also supply the proportions for mesh-based defaults.
    pin_diameter_percent: bpy.props.FloatProperty(default=5, min=0.001, max=100, options={'HIDDEN', 'SKIP_SAVE'})
    pin_depth_percent: bpy.props.FloatProperty(default=6, min=0.001, max=100, options={'HIDDEN', 'SKIP_SAVE'})
    fit_tolerance_percent: bpy.props.FloatProperty(default=DEFAULT_FIT_TOLERANCE_PERCENT, min=-99,
                                                  options={'HIDDEN', 'SKIP_SAVE'})

    def fit_clearance_mm(self):
        gap = FIT_PRESETS[self.fit_preset][1]
        return self.fit_tolerance_mm if gap is None else gap

    def draw(self, context):
        for prop in ("pin_count", "pin_diameter_mm", "pin_depth_mm", "fit_preset"):
            self.layout.prop(self, prop)
        if self.fit_preset == 'CUSTOM':
            self.layout.prop(self, "fit_tolerance_mm")

    def set_mesh_defaults(self, joint):
        is_set = self.properties.is_property_set
        if not is_set("fit_preset"):
            has_custom_fit = is_set("fit_tolerance_mm") or is_set("fit_tolerance_percent")
            self.fit_preset = 'CUSTOM' if has_custom_fit else 'NORMAL'
        if not is_set("pin_depth_mm"):
            depth = min(joint.span * self.pin_depth_percent / 100, joint.max_depth)
            self.pin_depth_mm = depth / joint.mm
        if is_set("pin_diameter_mm") and is_set("fit_tolerance_mm"):
            return
        requested = (self.pin_diameter_mm if is_set("pin_diameter_mm")
                     else joint.span / joint.mm * self.pin_diameter_percent / 100)
        try:
            _, limit = joint.face_layout(self.pin_count)
            limit_mm = limit / joint.mm
        except ValueError:
            # The preview reports an invalid layout and lets the user change the count.
            limit_mm = math.inf
        if not is_set("fit_tolerance_mm"):
            ratio = self.fit_tolerance_percent / 100
            fitted = min(requested, limit_mm / max(1.0, 1 + ratio))
            self.fit_tolerance_mm = fitted * ratio
        if not is_set("pin_diameter_mm"):
            available = limit_mm - max(0, self.fit_clearance_mm())
            # A preset can exceed the entire face. Keep a usable pin size so a
            # smaller clearance can restore the preview without retyping it.
            self.pin_diameter_mm = min(requested, available if available > 0 else limit_mm)

    def make_preview(self, context):
        joint = PinJoint(context)
        self.set_mesh_defaults(joint)
        return PinPreview(context, joint, self)

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        self.cancel(context)
        active_before = context.view_layer.objects.active
        try:
            joint = PinJoint(context)
            self.set_mesh_defaults(joint)
            placement = joint.layout(self.pin_count, self.pin_diameter_mm, self.pin_depth_mm, self.fit_clearance_mm())
            with edit_part_mesh(joint.pin_obj), edit_part_mesh(joint.hole_obj):
                add_cylinders(joint.pin_obj.data, placement.pin_centers, joint.direction,
                              placement.pin_radius, placement.pin_depth, joint.pin_obj.matrix_world.inverted())
                cut_pin_holes(context, joint.hole_obj, placement.hole_centers, joint.direction,
                              placement.hole_radius, placement.hole_depth)
        except (ValueError, RuntimeError) as error:
            context.view_layer.objects.active = active_before
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

        context.view_layer.objects.active = joint.pin_obj
        self.report({'INFO'}, f"Placed {self.pin_count} pin(s) at {placement.protrusion / joint.mm:.2f} mm depth "
                              f"on {joint.pin_obj.name}, with matching holes on {joint.hole_obj.name}.")
        return {'FINISHED'}


def write_part_stl(stream, obj, depsgraph, mm_per_unit, center_geometry):
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        if not mesh.loop_triangles:
            raise ValueError(f"{obj.name} has no triangles to export.")

        # Apply world rotation, scale and shear. Omitting translation puts the pivot at zero.
        linear = evaluated.matrix_world.to_3x3()
        used = {loop.vertex_index for loop in mesh.loops}
        vertices = {i: linear @ mesh.vertices[i].co for i in used}
        origin = Vector((0, 0, 0))
        if center_geometry:
            for axis in range(3):
                low = min(v[axis] for v in vertices.values())
                high = max(v[axis] for v in vertices.values())
                origin[axis] = (low + high) / 2
        for vertex in vertices.values():
            vertex -= origin
            vertex *= mm_per_unit

        stream.write(struct.pack("<80sI", b"Computational Fabrication - millimeters", len(mesh.loop_triangles)))
        facet = struct.Struct("<12fH")
        mirrored = linear.is_negative
        for triangle in mesh.loop_triangles:
            a, b, c = (vertices[i] for i in triangle.vertices)
            if mirrored:
                b, c = c, b
            normal = (b - a).cross(c - a).normalized()
            stream.write(facet.pack(*normal, *a, *b, *c, 0))
    finally:
        evaluated.to_mesh_clear()


def new_stl_file(directory, name, taken):
    stem = bpy.path.clean_name(name).strip(" .") or "Part"
    if PureWindowsPath(stem).is_reserved():
        stem = "_" + stem
    number = 1
    while True:
        filename = f"{stem}.stl" if number == 1 else f"{stem}_{number}.stl"
        number += 1
        if filename.casefold() in taken:
            continue
        path = directory / filename
        try:
            stream = path.open("xb")
        except FileExistsError:
            continue
        taken.add(filename.casefold())
        return path, stream


def selected_export_meshes(context):
    # The File menu and file browser do not always expose the viewport selection.
    layer = context.view_layer
    return [obj for obj in layer.objects if obj.type == 'MESH' and obj.select_get(view_layer=layer)]


class ExportSelectedPartsSTL(bpy.types.Operator):
    """Export each selected mesh to a separate STL in millimeters"""
    bl_idname = "export_mesh.selected_parts_stl"
    bl_label = "Export Selected Parts as STLs"

    directory: bpy.props.StringProperty(name="Output Folder", subtype='DIR_PATH', options={'SKIP_SAVE'})
    filter_folder: bpy.props.BoolProperty(default=True, options={'HIDDEN'})
    origin: bpy.props.EnumProperty(
        name="STL Origin",
        items=[('BOUNDS', "Geometry Center", "Center the bounds of the exported triangles at zero"),
               ('OBJECT', "Object Origin", "Place the object's existing pivot at zero")],
        default='BOUNDS',
    )

    def draw(self, context):
        self.layout.prop(self, "origin")

    def invoke(self, context, event):
        if not selected_export_meshes(context):
            self.report({'ERROR'}, "Select at least one mesh to export.")
            return {'CANCELLED'}
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        meshes = sorted(selected_export_meshes(context), key=lambda o: o.name)
        if not meshes:
            self.report({'ERROR'}, "Select at least one mesh to export.")
            return {'CANCELLED'}
        directory = Path(bpy.path.abspath(self.directory))
        if not self.directory or not directory.is_dir():
            self.report({'ERROR'}, "Choose an existing output folder.")
            return {'CANCELLED'}

        try:
            for obj in meshes:
                if obj.mode == 'EDIT':
                    obj.update_from_editmode()
            depsgraph = context.evaluated_depsgraph_get()
            mm_per_unit = 1000 * context.scene.unit_settings.scale_length
            taken = {entry.name.casefold() for entry in directory.iterdir()}
            with ExitStack() as rollback:
                for obj in meshes:
                    path, stream = new_stl_file(directory, obj.name, taken)
                    with stream:
                        rollback.callback(path.unlink)
                        write_part_stl(stream, obj, depsgraph, mm_per_unit, self.origin == 'BOUNDS')
                rollback.pop_all()
        except (OSError, ValueError, RuntimeError, OverflowError) as error:
            self.report({'ERROR'}, f"STL export failed. {error}")
            return {'CANCELLED'}
        self.report({'INFO'}, f"Exported {len(meshes)} STL file(s) to {directory}")
        return {'FINISHED'}


def export_menu_func(self, context):
    row = self.layout.row()
    row.operator_context = 'INVOKE_DEFAULT'
    row.operator(ExportSelectedPartsSTL.bl_idname, text="Selected Parts as STLs (.stl)")


def menu_func(self, context):
    commands = self.layout.column()
    commands.operator_context = 'INVOKE_DEFAULT'
    commands.operator(ObjectSplit.bl_idname)
    commands.operator(ObjectPlacePins.bl_idname)
    commands.operator(ExportSelectedPartsSTL.bl_idname)


def register():
    unregister()
    menu = bpy.types.VIEW3D_MT_object
    with ExitStack() as cleanup:
        for operator in (ObjectSplit, ObjectPlacePins, ExportSelectedPartsSTL):
            bpy.utils.register_class(operator)
            cleanup.callback(bpy.utils.unregister_class, operator)

        menu.append(menu_func)
        cleanup.callback(menu.remove, menu_func)
        bpy.types.TOPBAR_MT_file_export.append(export_menu_func)
        cleanup.callback(bpy.types.TOPBAR_MT_file_export.remove, export_menu_func)
        for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
            handlers.append(close_previews)
            cleanup.callback(handlers.remove, close_previews)
        cleanup.callback(close_previews)

        keyconfig = bpy.context.window_manager.keyconfigs.addon
        if keyconfig:
            km = keyconfig.keymaps.new(name='Object Mode', space_type='EMPTY')
            shortcut = km.keymap_items.new(ObjectSplit.bl_idname, 'F', 'PRESS')
            cleanup.callback(km.keymap_items.remove, shortcut)

        # Run Script creates fresh globals. Keep the exact cleanup handles on the
        # persistent menu type so the next execution can remove this registration.
        menu._comp_fab_split_pins_cleanup = cleanup.pop_all()


def unregister():
    menu = bpy.types.VIEW3D_MT_object
    cleanup = getattr(menu, "_comp_fab_split_pins_cleanup", None)
    if cleanup is not None:
        del menu._comp_fab_split_pins_cleanup
        cleanup.close()

if __name__ == "__main__":
    register()
