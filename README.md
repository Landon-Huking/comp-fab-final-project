# Print Model Separation - Blender Add-On

**Tested on 64-bit Windows with Blender 2.91.0.** Blender is the only download. The script runs directly in Blender’s bundled Python 3.7.7 (built with Microsoft C/C++ 19.16). [Download Blender 2.91](https://download.blender.org/release/Blender2.91/)

1. Unzip the project. In Blender’s **Scripting** workspace, open `main.py` in the Text Editor and click **Run Script**.
2. In **Object Mode**, select a mesh. With the pointer over the 3D Viewport, press **F3 → Split**, choose an axis and offset, then click **OK**.
3. Select two pieces that share a flat face. Press **F3 → Place Pins**, choose the fit, and click **OK**.
4. Select the finished pieces and use **File → Export → Selected Parts as STLs**. Choose a folder to save one STL per piece.
