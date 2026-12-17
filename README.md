# Print Model Separation - Blender Add-On

**Tested on 64-bit Windows with Blender 5.x.x** 

1. Download **comp_fab_slicing.zip** from the releases
2. In **Blender**, go to *Edit*, *Preferences*, *Extensions*, click the dropdown in the top right, *Install from disk*, choose **comp_fab_slicing.zip**
3. In **Object Mode**, select a mesh. With the pointer over the 3D Viewport, then slice in two different ways:
	-  **F3 → Split**, choose an axis and offset, then click **OK**. Select two pieces that share a flat face. Press **F3 → Place Pins**, choose the fit, and click **OK**.
	- **F3 → CMA Slice**, choose the number of pieces and directions of disassembly, then click **OK**
5. Select the finished pieces and use **File → Export → Selected Parts as STLs**. Choose a folder to save one STL per piece.