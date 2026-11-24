bl_info = {
    "name": "Computational Fabrication Model Slicing Project",
    "blender": (2, 80, 0),
    "category": "Object",
}

# The type warnings just shut intellisense up...
import bpy      # type: ignore
import bmesh    # type: ignore
 

"""
To use press f3 and search 'split', it will run the operator (the new object will be right 
above the old one, it might take a second if it does all the remeshing shit). Currently has
to be at original and splits along each axis plane


Notes:
- Currently the check for 'bad' meshes is counting # of non-manafold vertices but 
I'm not sure if that covers all cases. Also maybe we could also pass it through limited 
dissolve because decimate looks like shit

- Currently the plane position and normal passed to bisect_slice are in global coordinates 
but with the UI it might be easier to use local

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

        
    def get_contact_face_pairs(self, obj):
        pass
    
                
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
        
        # Slice dat shit 
        self.bisect_slice(obj, (0, 0, 0), (1, 0, 0))
        # self.bisect_slice(obj, (0, 0, 0), (0, 1, 0))
        # self.bisect_slice(obj, (0, 0, 0), (0, 0, 1))
        
        # Separate into multiple parts
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.separate(type="LOOSE")
        bpy.ops.object.mode_set(mode="OBJECT")

        return {'FINISHED'}
        
        
def menu_func(self, context):
    self.layout.operator(ObjectSplit.bl_idname)
    
addon_keymaps = []
        
        
def register():
    bpy.utils.register_class(ObjectSplit)
    
    # register custom menu callback for our add on
    bpy.types.VIEW3D_MT_object.append(menu_func) 
    
    # handle the keymap
    wm = bpy.context.window_manager
    km = wm.keyconfigs.addon.keymaps.new(name='Object Mode', space_type='EMPTY')

    kmi = km.keymap_items.new(ObjectSplit.bl_idname, 'F', 'PRESS', ctrl=False, shift=False)

    addon_keymaps.append((km, kmi))

def unregister():
    bpy.utils.unregister_class(ObjectSplit)
    bpy.types.VIEW3D_MT_object.remove(menu_func)
    
    # handle the keymap
    for km, kmi in addon_keymaps:
        km.keymap_items.remove(kmi)
    addon_keymaps.clear()

if __name__ == "__main__":
    register()