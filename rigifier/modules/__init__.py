"""Rigifier custom bone module registry and unified dispatch.

Each module kind registers a handler implementing:
    bone_names(mod)
    build_deform(arm, mod, height)
    sync_from_bones(rig, mod)
    build_controls(ctx, mod)
    setup_pose(ctx, mod)
    snap(context, rig, mod, to_ik)         # optional
    is_ik(rig, mod)                        # optional
    control_bone(rig, mod)                 # optional: primary control carrying ik/sim/curl props
    spawn_joints(kind, origin, height, segments, side)  # optional default placement
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from mathutils import Vector

from . import base
from .base import (
    BuildContext,
    KINDS,
    MECH_COLL,
    MOD_KIND,
    MOD_TAG,
    PLAN,
    PREFIX,
    SIM_PRESETS,
    VALID_KINDS,
    cleanup_aux,
    convert_module,
    load,
    make_grid_columns,
    mech_collection,
    mirror_module,
    mod_key,
    normalize,
    resample_joints,
    resample_module,
    save,
    suffix_of,
)

_HANDLERS: dict[str, Any] = {}
_BUILTINS_LOADED: bool = False


def register_handler(kind: str, handler) -> None:
    _HANDLERS[kind] = handler


def handler_for(kind: str):
    """Return the module handler for `kind`, importing built-in modules lazily on first use."""
    global _BUILTINS_LOADED
    if not _BUILTINS_LOADED:
        _BUILTINS_LOADED = True
        _load_builtins()
    return _HANDLERS.get(kind) or _HANDLERS.get("tentacle")


def _load_builtins() -> None:
    for mod_name in ("limb", "tentacle", "sim", "socket"):
        try:
            __import__(f"{__name__}.{mod_name}")
        except ImportError:
            pass


def bone_names(mod: dict) -> list[str]:
    m = normalize(mod)
    h = handler_for(m["kind"])
    if h is not None and hasattr(h, "bone_names"):
        return h.bone_names(m)
    suf = suffix_of(m)
    return [f"{m['name']}_{i:02d}{suf}" for i in range(1, len(m["joints"]))]


def find_module(rig, key_or_bone: str) -> dict | None:
    """Find the module dict in `rig` matching a module key ('tail', 'leg.L') or any of its bones."""
    mods = load(rig)
    # Direct key match
    for m in mods:
        if mod_key(m) == key_or_bone or m["name"] == key_or_bone:
            return m
    # Bone tag match
    if key_or_bone in rig.data.bones:
        tag = rig.data.bones[key_or_bone].get(MOD_TAG)
        if tag:
            for m in mods:
                if mod_key(m) == tag:
                    return m
    # Deform/control bone name fallback
    strip = key_or_bone[2:] if key_or_bone.startswith("c_") else key_or_bone
    for m in mods:
        names = bone_names(m)
        if key_or_bone in names or strip in names:
            return m
        for bn in names:
            if strip.startswith(bn):
                return m
    return None


def build_deform(arm, mods: list[dict], height: float) -> None:
    """In edit mode: create deform bones for every custom module."""
    for raw in mods:
        m = normalize(raw)
        h = handler_for(m["kind"])
        if h is not None:
            h.build_deform(arm, m, height)


def sync_from_bones(rig, mods: list[dict]) -> list[dict]:
    """Read edited deform bone positions back into every module's plan."""
    out = []
    for raw in mods:
        m = normalize(raw)
        h = handler_for(m["kind"])
        if h is not None and hasattr(h, "sync_from_bones"):
            m = h.sync_from_bones(rig, m)
        else:
            bones = rig.data.bones
            names = bone_names(m)
            if names and all(n in bones for n in names):
                js = [list(bones[names[0]].head_local)] + [list(bones[n].tail_local) for n in names]
                m["joints"] = [[float(c) for c in j] for j in js]
        out.append(m)
    return out


def build_controls(ctx: BuildContext, mods: list[dict]) -> None:
    """In edit mode: create control and mechanism bones for every custom module."""
    for raw in mods:
        m = normalize(raw)
        h = handler_for(m["kind"])
        if h is not None:
            h.build_controls(ctx, m)


def setup_pose(ctx: BuildContext, mods: list[dict]) -> None:
    """In object mode: wire constraints, drivers, widgets, collections, and aux sim/spline objects."""
    keep_aux: set[str] = set()
    for raw in mods:
        m = normalize(raw)
        h = handler_for(m["kind"])
        if h is not None:
            used = h.setup_pose(ctx, m)
            if used:
                keep_aux.update(used)
    cleanup_aux(ctx.rig, keep_aux)


def snap_module(context, rig, mod_or_key, to_ik: bool) -> bool:
    """Zero-jump FK/IK switch for any custom module."""
    m = mod_or_key if isinstance(mod_or_key, dict) else find_module(rig, mod_or_key)
    if m is None:
        return False
    m = normalize(m)
    h = handler_for(m["kind"])
    if h is not None and hasattr(h, "snap"):
        return bool(h.snap(context, rig, m, to_ik))
    return False


def is_module_ik(rig, mod_or_key) -> bool | None:
    """Return True if the module is currently in IK, False if FK, None if it has no IK switch."""
    m = mod_or_key if isinstance(mod_or_key, dict) else find_module(rig, mod_or_key)
    if m is None:
        return None
    m = normalize(m)
    h = handler_for(m["kind"])
    if h is not None and hasattr(h, "is_ik"):
        return h.is_ik(rig, m)
    return None


def primary_control(rig, mod_or_key) -> str | None:
    """Return the main pose bone carrying properties (ik, sim, curl, stretch) for this module."""
    m = mod_or_key if isinstance(mod_or_key, dict) else find_module(rig, mod_or_key)
    if m is None:
        return None
    m = normalize(m)
    h = handler_for(m["kind"])
    if h is not None and hasattr(h, "primary_control"):
        return h.primary_control(rig, m)
    return None


def default_spawn_joints(kind: str, origin: Vector, height: float, segments: int = 3, side: str = "") -> list[list[float]]:
    """Reasonable starter joint chain when spawning a module directly without mesh tracing."""
    o = Vector(origin)
    sx = 1.0 if side == "L" else (-1.0 if side == "R" else 0.0)
    if kind == "limb":
        segments = max(2, int(segments))
        length = 0.45 * height
        out = []
        for i in range(segments + 1):
            t = i / segments
            # Gentle zigzag/knee bend so pole plane is immediately well-defined.
            bend = math.sin(math.pi * t) * 0.06 * height
            x = o.x + sx * t * 0.35 * height
            y = o.y - bend
            z = o.z - t * length
            out.append([float(x), float(y), float(z)])
        return out
    if kind == "tentacle":
        segments = max(2, int(segments))
        length = 0.5 * height
        out = []
        for i in range(segments + 1):
            t = i / segments
            x = o.x + sx * t * 0.15 * height
            y = o.y + t * length
            z = o.z - 0.12 * height * math.sin(math.pi * t)
            out.append([float(x), float(y), float(z)])
        return out
    if kind in ("hair", "cloth"):
        segments = max(2, int(segments))
        length = 0.35 * height if kind == "hair" else 0.55 * height
        out = []
        for i in range(segments + 1):
            t = i / segments
            out.append([float(o.x), float(o.y + 0.04 * height * t), float(o.z - t * length)])
        return out
    if kind == "aim":
        return [[float(o.x), float(o.y), float(o.z)], [float(o.x), float(o.y - 0.08 * height), float(o.z)]]
    # socket
    return [[float(o.x), float(o.y), float(o.z)], [float(o.x), float(o.y), float(o.z + 0.1 * height)]]
