"""Rigifier: one-click humanoid rig, skin and game engine export for Blender."""

from . import ui


def register():
    ui.register()


def unregister():
    ui.unregister()
