"""Run one workflow in a disposable Blender process, including file reloads."""

import os
from pathlib import Path
import sys
import unittest

import bpy

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent), str(here), str(here / "checks")]
from dev import FIXTURES
import rigifier
from rigifier import pipeline

rigifier.register()
bpy.ops.wm.open_mainfile(filepath=os.path.join(FIXTURES, "male_stylized.blend"), load_ui=False)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
pipeline.rig_character(bpy.context, meshes)
suite = unittest.defaultTestLoader.loadTestsFromName(sys.argv[-1])
if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
    raise RuntimeError("Blender workflow failed")
