"""
Computational design of coordinate-motion assemblies (Lu et al.).

    design = design_assembly(bm, directions)       # inside Blender
    for face in design.faces:
        face.part_i, face.part_j, face.kind        # kind: contact / connecting / core / outer
        face.corners                               # (4, 3) corners ((3, 3) for core faces)
    for volume in design.volumes:
        vertices, polygons = volume.mesh()         # closed cutting volume of volume.part
"""

from .contacts import ContactFace
from .designer import AssemblyDesign, DesignSettings, design_assembly, design_from_sphere
from .volumes import PartVolume
