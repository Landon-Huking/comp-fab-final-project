bl_info = {
    "name": "Computational Fabrication Model Slicing Project",
    "blender": (2, 80, 0),
    "category": "Object",
}

import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import combinations

# The type warnings just shut intellisense up...
import bpy      # type: ignore
import bmesh    # type: ignore
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector, geometry  # type: ignore
 

"""
To use press f3 and search 'split', it will run the operator (the new object will be right 
above the old one, it might take a second if it does all the remeshing shit). Currently has
to be at original and splits along each axis plane

After splitting, select two pieces with touching planar faces in Object Mode.
Press F3 and search 'Place Pins', then set the count and depth in the floating panel.
Pan, orbit or zoom to inspect the orange pins. Press Enter to apply or Esc to cancel.
The command adds pins and matching holes directly to the selected parts.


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


class ObjectSplit(bpy.types.Operator):
    """Slice n dice"""                  # Tooltip    
    bl_idname = "object.split"          # Unique ID for buttons / menu items to reference
    bl_label = "Split"                  # Display name
    bl_options = {'REGISTER', 'UNDO'}   # Enable undo and 'register' which records the op in the users
                                        # 'Adjust Last Operator' panel (I believe like the mesh parameters
                                        # when adding a new 
    
    def get_target_obj(self, context):
        """Returns the single active selected object in OBJECT mode if there is one, None otherwise"""

        bpy.ops.object.mode_set(mode="OBJECT")

        target_obj = context.active_object
        if  (target_obj is None) or (target_obj not in context.selected_objects) or (len(context.selected_objects) > 1):
            self.report({"ERROR"}, "Select a single object to use 'Slice'")
            return None
        
        return target_obj

    
    def hard_copy(self, obj):
        """Makes a non-linked copy of an object"""

        new_obj = obj.copy()
        new_obj.data = obj.data.copy() 
        return new_obj
 
        
    def prep_for_slicing(self, obj):
        """Checks for and tries to fix 'bad' meshes and applies all modifiers"""
        
        # NOTE: 0.01 for both works of Suzanne but really hurts performance 
        REMESH_VOXEL_SIZE   = 0.01
        DECIMATE_RATIO      = 0.01
 
 
        # If there are non-manafold vertices, add remesh and decimate mods
        bpy.context.view_layer.objects.active = obj    
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="VERT")
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.mesh.select_non_manifold()
        
        if bpy.context.edit_object.data.total_vert_sel > 0:
            remesh = obj.modifiers.new(name="remesh", type="REMESH")    
            remesh.voxel_size = REMESH_VOXEL_SIZE    
            decimate = obj.modifiers.new(name="decimate", type="DECIMATE")
            decimate.ratio = DECIMATE_RATIO
        
        
        # Apply modifiers top to bottom
        bpy.ops.object.mode_set(mode="OBJECT")
        for mod_name in obj.modifiers.keys():
            bpy.ops.object.modifier_apply(modifier=mod_name)
            
        
    def bisect_slice(self, obj, plane_pos, plane_norm):
        """
        Does a full plane slice of an objects mesh. Pretty much implements the bisect tool but it actually separates the
        pieces and fills the holes created on both sides. Although the mesh is disconnected it's kept as a single object.

        bm is 'bmesh', Blender's internal mesh rep and is what the UI operators use behind the scenes
        """


        BISECT_THRESHOLD = 0.0001


        # Helper that makes list of all geometry primitives in bmesh because some bmesh operators expect it
        def bm_to_geom(bm):
            return bm.verts[:] + bm.edges[:] + bm.faces[:]
    
    
        # Wrapper for bisect_plane that fills cut face
        def slice(bm, clear_inner, clear_outer):

            cut_geometry = bmesh.ops.bisect_plane(
                bm,
                geom=bm_to_geom(bm),
                plane_co=plane_pos,
                plane_no=plane_norm,
                dist=BISECT_THRESHOLD,
                clear_outer=clear_outer,
                clear_inner=clear_inner
            )["geom_cut"]

            # cut_geometry also contains vertices, so filter for edges, then fill 
            cut_edges = [cut for cut in cut_geometry if isinstance(cut, bmesh.types.BMEdge)] 
            bmesh.ops.holes_fill(bm, edges=cut_edges, sides=0)
            
            return bm
            
            
        # Take the two slices (inner/outer is blender termanology bisect uses to distinguish the two sides)
        bm_inner = bmesh.new()
        bm_inner.from_mesh(obj.data)
        bm_outer = bm_inner.copy()

        bm_inner = slice(bm_inner, clear_inner=False, clear_outer=True)
        bm_outer = slice(bm_outer, clear_inner=True, clear_outer=False)
        
        
        # Combine into single bmesh using temporary mesh object b/c
        # the built in call to do this is 'Not Implemented Yet' 🗿
        bm_combined = bm_inner.copy()
        
        temp_mesh = bpy.data.meshes.new("mesh")
        bm_outer.to_mesh(temp_mesh) 
        bm_combined.from_mesh(temp_mesh)
        bpy.data.meshes.remove(temp_mesh)
        
        # Replace original mesh with the new combined mesh
        bm_combined.to_mesh(obj.data) 
        obj.data.update()
        
        bm_inner.free()
        bm_outer.free()
        bm_combined.free()

                
    def execute(self, context):
        
        # Make hard copy of selected object
        target_obj = self.get_target_obj(context)
        if target_obj is None:
            return {"CANCELLED"}  
        obj = self.hard_copy(target_obj)
        
        
        #! TEMPORARY UNTIL WE DECIDE WHERE TO PUT THE NEW OBJECT
        context.collection.objects.link(obj)
        obj.location.z += obj.dimensions.z * 1.5
        target_obj.select_set(False)

        # Select the new object
        context.view_layer.objects.active = obj
        
        # Conditional remeshing and applying modifiers
        self.prep_for_slicing(obj)
        
        # Slice dat shit (seems to be local coordinates)
        self.bisect_slice(obj, (0, 0, 0), (1, 0, 0))
        self.bisect_slice(obj, (0, 0, 0), (0, 1, 0))
        self.bisect_slice(obj, (0, 0, 0), (0, 0, 1))
        
        # Separate into multiple parts
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.separate(type="LOOSE")
        bpy.ops.object.mode_set(mode="OBJECT")

        return {'FINISHED'}
        
        
# Placement ratios and millimeter dimensions from pinPlacementScript.txt.
PIN_DIAMETER_RATIO = 0.05
PIN_SPACING_RATIO = 0.35
EDGE_MARGIN_RATIO = 0.02
HOLE_CLEARANCE_MM = 0.10
HOLE_DIAMETER_BONUS_MM = 0.30
PIN_EMBED_MM = 0.5
BOOLEAN_OVERLAP_MM = 0.2
FACE_TOLERANCE_MM = 0.5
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


def pin_layout(reference, target, mm, pin_count):
    origin, axis_x, axis_y = reference["axes"]
    hull = reference["hull"]
    target_hull, _ = face_hull(target["vertices"], origin, axis_x, axis_y)

    xmin, xmax = min(p.x for p in hull), max(p.x for p in hull)
    ymin, ymax = min(p.y for p in hull), max(p.y for p in hull)
    width, height = xmax - xmin, ymax - ymin
    face_size = min(width, height)
    margin = face_size * EDGE_MARGIN_RATIO
    desired_diameter = face_size * PIN_DIAMETER_RATIO + HOLE_DIAMETER_BONUS_MM * mm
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
        hole_diameter = min(desired_diameter, 2 * (clearance - margin),
                            spacing / (1 + PIN_SPACING_RATIO))
        pin_diameter = hole_diameter - HOLE_CLEARANCE_MM * mm
        if pin_diameter > 0:
            world_positions = [origin + axis_x * p.x + axis_y * p.y for p in positions]
            return world_positions, pin_diameter, hole_diameter
    raise ValueError(f"The shared mating face cannot fit the requested {pin_count}-pin layout.")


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
        ref, target = find_mating_surfaces(pin_obj, hole_obj, FACE_TOLERANCE_MM * self.mm)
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

    def layout(self, count, depth_mm):
        positions, pin_diameter, hole_diameter = pin_layout(self.reference, self.target, self.mm, count)
        length = min(depth_mm * self.mm, self.max_depth)
        embed = min(PIN_EMBED_MM * self.mm, length * 0.2)
        return PinPlacement(
            pin_centers=[p + self.direction * ((length - embed) / 2) for p in positions],
            hole_centers=[p + self.direction * (self.gap + length / 2) for p in positions],
            pin_radius=pin_diameter / 2, hole_radius=hole_diameter / 2,
            pin_depth=length + embed, hole_depth=length + 2 * BOOLEAN_OVERLAP_MM * self.mm,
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


class PinControls:
    """Floating controls in region coordinates. Only panel interactions consume input."""
    width, height = 248, 157
    fields = (("pin_count", "Pins", 89), ("pin_depth_mm", "Depth (mm)", 59))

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
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), 'WINDOW', 'POST_PIXEL')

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
        self.box(0, 124, self.width, 33, (0.10, 0.10, 0.10))
        self.text(12, 135, "Place Pins")
        for prop, label, y in self.fields:
            value = getattr(self.preview.operator, prop)
            self.text(12, y + 7, label)
            self.button(99, y, 24, "−", control)
            editing = self.editing == prop
            display = self.buffer + "|" if editing else f"{value:g}"
            self.button(125, y, 85, display, accent if editing else control)
            self.button(212, y, 24, "+", control)
        if self.preview.error:
            self.text(12, 39, "This layout does not fit the face")
        elif self.preview.depth_mm + 1e-6 < self.preview.operator.pin_depth_mm:
            self.text(12, 39, f"Limited to {self.preview.depth_mm:.3f} mm")
        self.button(12, 8, 109, "OK", control if self.preview.error else accent)
        self.button(127, 8, 109, "Cancel", control)

    def edit_key(self, event):
        if event.type in {'RET', 'NUMPAD_ENTER', 'TAB'}:
            self.editing = None
            return
        char = event.ascii
        if event.type == 'BACK_SPACE':
            self.buffer = "" if self.replace_text else self.buffer[:-1]
        elif char and (char in "0123456789" or (char == "." and self.editing == "pin_depth_mm")):
            value = ("" if self.replace_text else self.buffer) + char
            if len(value) > 10 or value.count(".") > 1:
                return
            self.buffer = value
        else:
            return
        self.replace_text = False
        if self.buffer and self.buffer != ".":
            op = self.preview.operator
            prop = op.properties.bl_rna.properties[self.editing]
            value = int(self.buffer) if self.editing == "pin_count" else float(self.buffer)
            setattr(op, self.editing, min(prop.hard_max, max(prop.hard_min, value)))

    def event(self, event):
        mx, my = event.mouse_x - self.region.x, event.mouse_y - self.region.y
        if self.drag and event.type == 'MOUSEMOVE':
            self.x, self.y = mx - self.drag[0], my - self.drag[1]
            self.clamp_position()
            return 'HANDLED'
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and self.pressed:
            self.drag = None
            self.pressed = False
            return 'HANDLED'
        if self.editing and event.value == 'PRESS' and (
                event.ascii or event.type in {'BACK_SPACE', 'RET', 'NUMPAD_ENTER', 'TAB'}):
            self.edit_key(event)
            return 'HANDLED'
        if event.type != 'LEFTMOUSE' or event.value != 'PRESS' or event.alt:
            return None
        x, y = (mx - self.x) / self.scale, (my - self.y) / self.scale
        self.editing = None
        if not (0 <= x <= self.width and 0 <= y <= self.height):
            return None
        self.pressed = True
        if y >= 124:
            self.drag = mx - self.x, my - self.y
        elif 8 <= y <= 32:
            if 12 <= x <= 121 and not self.preview.error:
                return 'APPLY'
            if 127 <= x <= 236:
                return 'CANCEL'
        for prop, _, bottom in self.fields:
            if bottom <= y <= bottom + 24:
                op = self.preview.operator
                value = getattr(op, prop)
                if 125 <= x <= 210:
                    self.editing, self.buffer, self.replace_text = prop, f"{value:g}", True
                elif 99 <= x <= 123 or 212 <= x <= 236:
                    setattr(op, prop, value + (1 if x >= 212 else -1))
        return 'HANDLED'


class PinPreview:
    def __init__(self, context, joint, operator):
        self.joint = joint
        self.window = context.window
        self.operator = operator
        self.settings = self.wireframe = self.batch = self.shader = None
        self.error = ""
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), 'WINDOW', 'POST_VIEW')
        try:
            self.controls = PinControls(context, self)
        except Exception:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, 'WINDOW')
            raise
        active_pin_previews.add(self)

    def redraw(self):
        for area in self.window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()

    def update(self, count, depth):
        if self.settings == (count, depth):
            return False
        self.settings = count, depth
        self.batch = self.wireframe = None
        self.error = ""
        try:
            placement = self.joint.layout(count, depth)
            self.wireframe = pin_wireframe(placement, self.joint.direction)
            self.depth_mm = placement.protrusion / self.joint.mm
        except (ValueError, RuntimeError) as error:
            self.error = str(error)
        self.redraw()
        return True

    def draw(self):
        if bpy.context.window != self.window:
            return
        self.update(self.operator.pin_count, self.operator.pin_depth_mm)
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
            active_pin_previews.discard(self)
            self.redraw()


active_pin_previews = set()


def window_pin_preview(context):
    return next((p for p in active_pin_previews if p.window == context.window), None)


@bpy.app.handlers.persistent
def close_pin_previews(_scene=None):
    for preview in tuple(active_pin_previews):
        preview.close()


class ObjectPlacePins(bpy.types.Operator):
    """Add alignment pins and matching holes to the two selected mesh parts"""
    bl_idname = "object.place_pins"
    bl_label = "Place Pins"
    bl_options = {'REGISTER', 'UNDO'}

    pin_count: bpy.props.IntProperty(
        name="Pin Count", description="Number of matching pins and holes",
        default=6, min=1, max=64,
    )
    pin_depth_mm: bpy.props.FloatProperty(
        name="Pin Depth (mm)",
        description="Protruding pin length, limited to 45% of the receiving part's thickness",
        default=6.0, min=0.001, precision=3,
    )

    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D':
            self.report({'ERROR'}, "Start Place Pins in the 3D Viewport.")
            return {'CANCELLED'}
        if window_pin_preview(context):
            self.report({'INFO'}, "A pin preview is already open in the 3D Viewport.")
            return {'CANCELLED'}
        try:
            joint = PinJoint(context)
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self._preview = PinPreview(context, joint, self)
        try:
            self._preview.update(self.pin_count, self.pin_depth_mm)
            context.window_manager.modal_handler_add(self)
        except Exception:
            self.cancel(context)
            raise
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        preview = self._preview
        if preview.handle is None:
            return {'CANCELLED'}
        joint = preview.joint
        if context.mode != 'OBJECT' or set(context.selected_objects) != {joint.pin_obj, joint.hole_obj}:
            self.cancel(context)
            self.report({'INFO'}, "Pin preview closed because the selected parts changed.")
            return {'CANCELLED'}
        if event.type == 'ESC' and event.value == 'PRESS':
            self.cancel(context)
            return {'CANCELLED'}
        action = preview.controls.event(event)
        if action == 'HANDLED':
            preview.update(self.pin_count, self.pin_depth_mm)
            preview.redraw()
            return {'RUNNING_MODAL'}
        if action == 'CANCEL':
            self.cancel(context)
            return {'CANCELLED'}
        if action == 'APPLY' or (event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS'):
            return self.execute(context)
        preview.update(self.pin_count, self.pin_depth_mm)
        return {'PASS_THROUGH'}

    def cancel(self, context):
        preview = getattr(self, "_preview", None)
        if preview:
            preview.close()
            self._preview = None

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        self.cancel(context)
        active_before = context.view_layer.objects.active
        try:
            joint = PinJoint(context)
            placement = joint.layout(self.pin_count, self.pin_depth_mm)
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
        self.report({'INFO'}, f"Placed {self.pin_count} pin(s) at {placement.protrusion / joint.mm:.3f} mm depth "
                              f"on {joint.pin_obj.name}, with matching holes on {joint.hole_obj.name}.")
        return {'FINISHED'}


def menu_func(self, context):
    self.layout.operator(ObjectSplit.bl_idname)
    row = self.layout.row()
    row.operator_context = 'INVOKE_DEFAULT'
    row.operator(ObjectPlacePins.bl_idname)


def register():
    unregister()
    menu = bpy.types.VIEW3D_MT_object
    with ExitStack() as cleanup:
        for operator in (ObjectSplit, ObjectPlacePins):
            bpy.utils.register_class(operator)
            cleanup.callback(bpy.utils.unregister_class, operator)

        menu.append(menu_func)
        cleanup.callback(menu.remove, menu_func)
        bpy.app.handlers.load_pre.append(close_pin_previews)
        cleanup.callback(bpy.app.handlers.load_pre.remove, close_pin_previews)
        cleanup.callback(close_pin_previews)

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
