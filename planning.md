Might be nice to make it non destructive so that they can maybe change the parameters
the the model after the slice and it will still work just fine... in the donut tutorial
this is done by using modifiers rather than direction editing the geometry itself.

'Applying' the modifier in the modifiers tab is what actually makes the change perminant
and visible in the object mode even if you delete the model you subtracted from your model.
Just make sure you 'apply' in order since when I was trying to apply a subtract, it applied
and then the rest of the modifiers came in after and tried to fill the hole.

You can edit edges, faces, and vertices with the same nav tools as the entire object as
long as you are in edit mode.

Extrude tool will automatically follow surface normal and will 

Loop Cut: 
	- Automatically adds edges in a loop around the mesh
	- Fairly good even with complex geometry as it can kind of take the average of both sides
	- Still kind of messy tho

Knife Tool:
	- Can draw path on surface that will turn into new edges across the faces it cuts
	- NO FLOATING HOLES ALLOWED -> IG it's internal representation relies a lot on connectivity
	- If you have some faces selected and press shift+k, (k by itself is knife) it will only
	cut along the designated face
	- Double click will end the current cut at the location but it won't lock it in, you can
	keep adding cuts in that run before finally pressing enter lock ts in. It will also try 
	and close the loop of the starting position even if it is not on the same face. Seems
	to take the shortest path. Or left click to just break with filling or adding that last cut.
	- Left click and drag lets you glide around mouse and it will just add new connections every
	time you pass over edge or vertex.
	- Shift will snap to center of any edges your cut ends on.

	- Pressing c turns on cut through and a slice you make will kind of warp around the object as if the 
	slice had just kept on going through. It uses your current viewing position.

Bisect Tool:
	- Holds down left click on knife tool to find it
	- Need to first select the entire mesh 
	- Left you literally slice along a plane just like we wanted and it seems you can
	directly edit the plane parameters.
	- 'Axis Threshold' says it's a slider for trying to preserve geometry along the plane
	but it looks like it just makes the edges rougher. At zero it makes it a perfect plane 
	plane tho.
	- I noticed that if you slice where the mode seems to have holes it's there are
	holes in the flat cut surface tho
	- When cut is selected, press v to rip them off. Then you can click on one side
	and hit ctrl-l to get all linked geometry. Then because your still in edit model they 
	are still the same global object so with one half selected hit p and choose 'by selection'
	to make it a new global object 

	- To fill in (because this method doesn't let you do that when separating), select the vertices
	on the edge loop by being in edit mode, vertex select mode, and click on any of the vertices on 
	the edge with shift-alt then hit 'f' to fill
	- It only affects selected edges which might be useful

Anything we want to do procedural like maybe parameterized joints could be done with
geometry nodes I think.


Things to think about when trying to find optimal print orientation and slicing areas
Orientation
- Maximizing first layer surface area
- Minimize overhang
Slicing:
- If we are adding slicing and supports the inside volume is no longer going to be
the same uniform fill so the center of mess may get thrown off. Could be a neat QOL feature
to show whether or not it will be able to stand up on it's own after printing!!!


Making Addons:
	With python tooltips enabled you can hover over buttons/menus in 




To see print outputs go to 'Window', 'Toggle System Console'
Seems names are object unique IDs so ig you gotta be careful if names get changed...

The object/data classes cannot be created directly by calling the class. Blender wants it all to be managed
by them so you need to  use built in API methods.

Context is read only (containing things like currently selected object) but there are methods 
to change them (and changing bpy.data may indirectly change things)

This seems like overall good advice:
	Seems most ops need to be in the right context (e.g. correct menu) and they interally call
	these polls which just return true or false (whether the context is correct or not) but 
	inside the ops themselves they raise runtime errors so best to check yourself before using them.

	To avoid using try-except clauses wherever operators are called, you can call the operator’s own poll() 
	function to check if it can run the operator in the current context.

bpy.ops.script.reload() will reload and clear everything you've done in temporary scripts
without having to actually close blender and reopen it

BE MINDFULL OF THIS: IDs have their own garbage-collection system which frees unused IDs when saving.

"Rather than using bpy.context.scene, we use the context.scene argument passed to execute(). In most cases 
these will be the same. However in some cases, operators will be passed a custom context so script authors 
should prefer the context argument passed to operators."


RIGHT CLICKING ON AN FIELD IN THE UI HAS THE OPTION "COPY FULL DATA PATH" which will give you the access
semantics in python notation. TS is so well thought out lmao


the register function is called whenever the user enables the plugin and it sets everything up (adds menu
items, defines operators, buttons, etc.) and is RERUN everytime the user opens/restarts blender if it 
is enabled in their preferences/settings menu. Unregister is called whenever they disable it so it's CRITICAL
that everything is removed properly so that shit doesn't add up (but a restart should fix that regardless because
it knows what the default settings should be)

- Careful w/ meshes that aren't entirely solid, when you cut them you may not get a continuous boundary to fill on. 
The fill parameter in 'bisect' seems to do the job tho.
- Can alt click to do the 'bpy.ops.mesh.loop_select()' operation to get the loop selection back after doing the bisect

- Separate by loose parts struggles with meshes that have disconnected parts (e.g. Suzanne's eye balls aren't part of 
the original mesh so they split into individual parts). 
	- Maybe we start the operation by merging everything together -> Although if the user had the parts separate on purpose
	it seems like it would be hard to unmerge after the split and fill.
		- There is a 'Merge by distance' operation called 'bpy.ops.mesh.remove_duplicates'
	- Maybe we could just select all parts/points on one side of the plane

- It seems like this will need to be a tool that is ran AFTER ALL MODIFIERS HAVE BEEN APPLIED since if I bisect something 
with, e.g., subdivision surface the modifer will apply to the inner cut face too and it looks pretty bad. 
	- Maybe we add a warning if there are unapplied modifiers to the object and tell them to apply or give a button that applies all
	in order before performing the cut. Finding which modifiers would be difficult, there are a ton and lots probably only
	cause problems with specific parameters. 
	- Is there a way to exclude the new cut face from the modifiers? Seems theres something called 'vertex groups' but even 
	subdivision surface doesn't 

	- For subdivision surface I suppose you could apply something like 'inset' but again I have no clue if that will
	work for all cases. It seems to leave a seem and I'm not if you could 

- There should be an option to delete the original model or just create the splits and move them to some other collection
or maybe just translate them to the side. Maybe it could load a new scene with a preview of the print bed and the object so that
we can delete shit as we please without threatening the original model. And in the 'printing/cutting/jointing' scene it wont
allow objects that have modifiers still on them and will ask them to apply, if they want us to apply it for them, etc.
	- QOL
		- For new users tell them that it's a new scene and how to switch back to the original
		- Have a way to save 'cutting' parameters. Because we force them to apply modifiers maybe they want to edit the object after
		they have cut. They 'can' in that they now have multiple objects, but they can't edit the original parameters like cut locations
		and what not. Maybe applying the same cut parameters to the same model wouldn't work with their changes but it's worth a shot.
		- There is a 'selectable' attribute in the editor, object, visibility, selectable (bpy.context.object.hide_select) which could 
		be used for the bed size model

- This article talks about splitting with boolean operations:
	https://blender.stackexchange.com/questions/228030/how-to-bisect-a-mesh-into-two-parts-but-filling-both-halves
	Plane just needs to have some thickness (see 'solidify' modifier)

	
- Need to be careful with the fill tool not working, sometimies there are multiple loops and if it doesn't automatically fill
(which is randomly happening to me with the bisect tool). Maybe I didn't merge properly, some folks online are just saying to 
reload blender lmao.

- Keep in mind the 'linked duplicate' thing, if you don't duplicate correctly operations applied to one will apply to the other


- Also note that if the object is hollow, the bisect won't fill in the hole, that can probably be desirable and undisirable...

- Sometimes the fill from the bisect tool just doesn't work... it seems to be when the loop gets too complicated or there are multiple loops 
along the plane
	- I'm doing this on the Suzanne model. And it seems to be doing it when the outside of the mesh isn't super clean...

    
	- For the Suzanne mesh I was able to clean up the eyes by being on edge select and doing, select all by type, non manafold and deleting a few
    times. (there are mesh, clean up mesh, functions but they didn't do anything here...) and then I tried to fill it in but was having trouble.
    
	- BUT, if you just fill with the edges from the bisect selected it does make a valid flat face. It's just that the face has a bunch of zclipping
	- The slices in the paper appear to be parts of planes (i.e. the contact surface is still flat but it doesn't take up the entire plane) which might
    be better suited for the boolean operations... but it's been being so buggy... I don't really fancy working directly on the mesh but the alternative
    might better. The problem is that the boolean operator doesn't seem to work well for really complicated meshes... although the boolean does seem to 
    create the face. Need to limit test this because another thing is that the thickness of the plane matters...
    
    - Actually the boolean thing works pretty well... Not sure what I was doing wrong before. Maybe this way we could compose the contact surfaces together 


	- I wonder tho... maybe you can compose each of the resulting partial planar slices as a boolean of what side of each full planar slice it's on.
		- Maybe worth just going back to the bisect tool here tho
        - On one pos side of cut 1, on neg side of cut 2, on pos side of cut 3 and just composite
    
	- It seems that for super thin planes (solidify 0.00001) it still draws the edge and it is indeed ripped but and trying to select by linked seems to
    have some error built into it to it selects everything... 0.0001 seems to work tho... REMEMBER TO APPLY TO THE SOLIDIFER MODIFIER. mm okay it seems 
    super inconsistent. Okay the thickness seems really dependent on the model and the angles. Maybe it's a precision problem so maybe I could just
    make the model super large and can keep the plane somewhat smaller
    
    The partial planar slicing is 
    

    - And it seems like you can clean up the edges on the face by manual selection and dissolve edge so maybe  

    - Maybe a remesh followed by decimate will work for dealing with degenerate geometry... 
    
I think in general we will have to have checks to make sure cuts actually work 

Then the process of adding joints, becuase of how messed up the faces can be, boolean applications would probably be better...



Main Notes:
- Bisect vs Boolean Difference
- Modifiers applied before 
- Messy meshes
- The type of slicing the paper uses

