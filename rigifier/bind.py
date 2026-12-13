"""Persist the original bind and sparse changes in the .blend, independent of object names."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from . import skin

WEIGHTS = "_rf_bind"
JOINTS = "_rf_bind_joints"
COLUMNS = "_rf_bind_columns"


def _key(ob, names):
    # Sculpting moves points without changing the vertex indices used by painted groups.
    loops = np.empty(len(ob.data.loops), np.int32)
    ob.data.loops.foreach_get("vertex_index", loops)
    h = hashlib.blake2b(loops, digest_size=16)
    h.update(json.dumps((len(ob.data.vertices), names)).encode())
    return h.hexdigest()


def _pack(W, base=None):
    ids = np.flatnonzero(W if base is None else W != base)
    return ids.astype("<u4").tobytes() + W.ravel()[ids].astype("<f4").tobytes()


def _unpack(W, data):
    if not isinstance(data, bytes) or len(data) % 8:
        raise ValueError("Invalid weight snapshot")
    n = len(data) // 8
    ids = np.frombuffer(data, "<u4", n)
    values = np.frombuffer(data, "<f4", n, 4 * n)
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Invalid weight value")
    W.ravel()[ids] = values


def _store(ob, names, W, painted, order):
    data = {"key": _key(ob, names), "base": _pack(W), "order": order}
    if painted is not None and painted.any():
        data["paint"] = np.flatnonzero(painted).astype("<u4").tobytes()
    ob[WEIGHTS] = data


def ordered(objects):
    """The saved layer and plate IDs refer to pieces in the original solve order."""
    def order(ob):
        data = ob.get(WEIGHTS)
        value = data.get("order") if hasattr(data, "get") else None
        return value if isinstance(value, int) else len(objects)

    return sorted(objects, key=order)


def remember(rig, objects, names, paint=None):
    """Start a new bind after rigging, Re-skin or changing the modules."""
    rig[JOINTS] = {b.name: [*b.head_local, *b.tail_local] for b in rig.data.bones if b.use_deform}
    rig[COLUMNS] = json.dumps(names)
    for i, ob in enumerate(objects):
        _store(ob, names, skin._read(ob, names), paint.get(ob.name) if paint else None, i)
    rig.pop("rf_w_digest", None)


def unchanged(rig, objects, names, joints, limit):
    """The last applied pose of the joints can be different from the original bind."""
    if rig.get("rf_max_weights") != limit or rig.get(COLUMNS) != json.dumps(names):
        return False
    for name in names:
        bone = rig.data.bones[name]
        if name not in joints or [*bone.head_local, *bone.tail_local] != list(joints[name]):
            return False
    return all(ob.get(WEIGHTS, {}).get("key") == _key(ob, names) for ob in objects)


def _snapshot(ob, names, W):
    data = ob.get(WEIGHTS)
    if data is None or data.get("key") != _key(ob, names):
        raise ValueError("Mesh or bone list changed")
    base = np.zeros_like(W)
    _unpack(base, data["base"])
    last = base
    if "delta" in data:
        last = base.copy()
        _unpack(last, data["delta"])
    painted = (W != last).any(1)
    if "paint" in data:
        painted[np.frombuffer(data["paint"], "<u4")] = True
    return base, painted


def module_paint(rig, objects, names):
    """Carry paint onto the new rig unless a bone supporting that vertex was removed."""
    previous = json.loads(rig.get(COLUMNS, "[]"))
    if not previous:
        return {}
    removed = [j for j, name in enumerate(previous) if name not in names]
    masks = {}
    for ob in objects:
        W = skin._read(ob, previous)
        try:
            _, mask = _snapshot(ob, previous, W)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            mask = W.any(1)
        if removed:
            mask &= ~W[:, removed].any(1)
        masks[ob.name] = mask
    return masks


def _changed_legacy(rig, current):
    """Older files kept one checksum for the whole character, with no per-vertex record."""
    saved = rig.get("rf_w_digest")
    if not saved:
        return False
    digest = hashlib.sha1()
    for name, W in sorted(current.items()):
        digest.update(name.encode())
        digest.update(np.rint(W.astype(float) * 50).astype(np.int16).tobytes())
    return saved != digest.hexdigest()


class Edit:
    """Compare actual weights with the last automatic write, including before a reload."""

    def __init__(self, rig, objects, names, joints, current):
        legacy = JOINTS not in rig
        if legacy:
            rig[JOINTS] = joints
            rig[COLUMNS] = json.dumps(names)
        protect = not legacy or _changed_legacy(rig, current)
        self.joints = rig[JOINTS]
        self.base = {}
        self.paint = {}
        self.kept = []
        for i, ob in enumerate(objects):
            W = current[ob.name]
            try:
                base, painted = _snapshot(ob, names, W)
            except (KeyError, IndexError, TypeError, ValueError, AttributeError):
                base = W
                painted = W.any(1) if protect else (np.abs(W * 1000 - np.rint(W * 1000)) > 0.0001).any(1)
                if protect and painted.any():
                    self.kept.append(ob.name)
                _store(ob, names, W, painted, i)
            self.base[ob.name] = base
            self.paint[ob.name] = painted

    def record(self, objects, names):
        for ob in objects:
            data = ob[WEIGHTS]
            # Blender 5.2 truncates in-place byte-string updates at the first NUL.
            for key in ("delta", "paint"):
                if key in data:
                    del data[key]
            data["delta"] = _pack(skin._read(ob, names), self.base[ob.name])
            data["paint"] = np.flatnonzero(self.paint[ob.name]).astype("<u4").tobytes()
