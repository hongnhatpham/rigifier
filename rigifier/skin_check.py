"""Spot stretched edges, opening seams and arms hidden inside the head."""

from __future__ import annotations

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from . import motion, pipeline, skeleton, skin

MAX_LINES = 256
STRETCH = 3.0
MIN_SPAN = 0.004  # ignore sub-pixel edges at a typical full-body view
_draw_handle = None


def _surface(ob, depsgraph, inv):
    ev = ob.evaluated_get(depsgraph)
    mesh = ev.data
    coords = np.empty((len(mesh.vertices), 3), np.float32)
    edges = np.empty((len(mesh.edges), 2), np.int32)
    mesh.vertices.foreach_get("co", coords.ravel())
    mesh.edges.foreach_get("vertices", edges.ravel())
    mat = np.array(inv @ ev.matrix_world, dtype=np.float32)
    return coords @ mat[:3, :3].T + mat[:3, 3], edges


def _lengths(points, edges):
    return np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)


def _contacts(points, edges, height):
    """Match split vertices exactly. For loose layers, allow sliding along either surface."""
    if not len(points):
        return np.empty((0, 2), int), np.empty((0, 3), int)
    grid = np.rint((points - points.min(0)) / (1e-5 * height)).astype(np.int64)
    order = np.lexsort(grid.T)
    same = np.flatnonzero((grid[order[1:]] == grid[order[:-1]]).all(1))
    twins = np.column_stack((order[same], order[same + 1]))
    piece = skin._groups(len(points), np.vstack((edges, twins))).ravel()
    pairs, nearby = [], []
    if piece.min() != piece.max():
        sites = np.delete(order, same + 1)
        tree = KDTree(len(sites))
        for i in sites:
            tree.insert(points[i], int(i))
        tree.balance()
        largest = np.bincount(piece).argmax()
        for i in sites[piece[sites] != largest]:
            matches = [(d, j) for _, j, d in tree.find_n(points[i], 12)
                       if d < .001 * height and piece[j] != piece[i] and (piece[j] == largest or j > i)]
            if not matches:
                continue
            _, j = min(matches)
            idx = 2 * (len(twins) + len(pairs))
            pairs.append((i, j))
            for side, (a, b) in enumerate(((i, j), (j, i))):
                nearby.extend((idx + side, a, k) for _, k, d in tree.find_n(points[a], 24)
                              if d < .012 * height and piece[k] == piece[b] and k != b)
    return np.vstack((twins, np.array(pairs, int).reshape(-1, 2))), np.array(nearby, int).reshape(-1, 3)


def _distances(points, pairs, nearby):
    widths = np.repeat(_lengths(points, pairs), 2)
    np.minimum.at(widths, nearby[:, 0], _lengths(points, nearby[:, 1:]))
    return widths.reshape(-1, 2)


def _joint(rig, point):
    bones = (b for b in rig.data.bones if b.use_deform and b.get(skeleton.ROLE) != "root"
             and not skeleton.helper(str(b.get(skeleton.ROLE, ""))))
    bone = min(bones, key=lambda b: (b.head_local - point).length_squared, default=None)
    return bone.name if bone else ""


def joint_label(name):
    base, _, side = name.partition(".")
    label = {"upperarm": "shoulder", "forearm": "elbow", "hand": "wrist", "thigh": "hip",
             "shin": "knee", "foot": "ankle"}.get(base, base.split("_0")[0].replace("_", " "))
    return ({"L": "Left ", "R": "Right "}.get(side, "") + label).capitalize()


def scan(context, rig):
    """Compare the same edges and contacts in each pose. Leave the worst pose on screen."""
    meshes = [ob for ob in pipeline.skinned_meshes(rig) if ob.visible_get()]
    if not meshes:
        raise RuntimeError("Show the character's meshes to check their skin")
    motion.hold(context, rig, "rest")
    try:
        dg = context.evaluated_depsgraph_get()
        inv = rig.matrix_world.inverted_safe()
        height = float(rig["rf_height"])
        rest, all_edges, offset = {}, [], 0
        for ob in meshes:
            points, edges = _surface(ob, dg, inv)
            rest[ob] = (points, edges, _lengths(points, edges), slice(offset, offset + len(points)))
            all_edges.append(edges + offset)
            offset += len(points)
        origin = np.vstack([row[0] for row in rest.values()])
        pairs, nearby = _contacts(origin, np.vstack(all_edges), height)
        initial = _distances(origin, pairs, nearby)
        surface = np.empty_like(origin)
        results = {}
        for kind in motion.TEST_POSES:
            motion.hold(context, rig, kind)
            worst, span, count, skipped = 0.0, 0.0, 0, 0
            joint, lines = "", []
            for ob, (points, edges, lengths, rows) in rest.items():
                posed, now = _surface(ob, dg, inv)
                if not len(edges) or len(points) != len(posed) or not np.array_equal(edges, now):
                    skipped += 1
                    surface[rows] = np.nan
                    continue
                surface[rows] = posed
                size = _lengths(posed, edges)
                bad = np.flatnonzero((size > MIN_SPAN * height) & (size > STRETCH * lengths)
                                     & (lengths > 1e-7 * height))
                if not len(bad):
                    continue
                count += len(bad)
                pick = bad[np.argsort(-size[bad])[:MAX_LINES]]
                lines.extend((float(size[i]), posed[edges[i]]) for i in pick)
                i = pick[0]
                if size[i] > span:
                    span, worst = float(size[i]), float(size[i] / lengths[i])
                    joint = _joint(rig, Vector(points[edges[i]].mean(axis=0)))
            opened = (_distances(surface, pairs, nearby) - initial).min(1)
            gaps = np.flatnonzero(opened > MIN_SPAN * height)
            width = 0.
            if len(gaps):
                pick = gaps[np.argsort(-opened[gaps])[:MAX_LINES]]
                lines.extend((float(opened[i]), surface[pairs[i]]) for i in pick)
                width = float(opened[pick[0]])
                if width > span:
                    joint = _joint(rig, Vector(origin[pairs[pick[0]]].mean(axis=0)))
            hit = {"count": count, "ratio": worst, "joint": joint, "skipped": skipped,
                   "gaps": len(gaps), "gap": width / height, "span": max(width, span),
                   "primary_gap": width > span,
                   "checked": len(rest) - skipped}
            if kind == "arms_up":
                overlap = motion.head_overlap(context, rig, meshes)
                if overlap:
                    hit["overlap"] = "".join(sorted({name[-1] for name in overlap}))
                    if not joint:
                        hit["joint"] = "upperarm." + hit["overlap"][0]
                    for a, b in overlap.values():
                        lines.append(((a - b).length, (a, b)))
                        hit["span"] = max(hit["span"], (a - b).length)
            if lines:
                hit["lines"] = np.array([v for _, v in sorted(lines, key=lambda x: -x[0])[:MAX_LINES]]).ravel().tolist()
            results[kind] = hit
        first = max(results, key=lambda k: (results[k]["span"], results[k]["checked"]))
        rig[motion.STATE]["checks"] = results
        motion.hold(context, rig, first)
    except Exception:
        motion.stop(context, rig)
        raise


def current(rig):
    state = rig.get(motion.STATE, {})
    return state.get("checks", {}).get(state.get("pose_name", ""))


def _draw():
    from gpu_extras.batch import batch_for_shader
    import gpu

    rig = pipeline.rig_of(bpy.context.active_object)
    if rig is None or not rig.visible_get() or not bpy.context.space_data.overlay.show_overlays:
        return
    result = current(rig)
    if not result or "lines" not in result:
        return
    vertices = np.array(result["lines"], dtype=np.float32).reshape(-1, 3)
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINES", {"pos": vertices})
    with gpu.matrix.push_pop():
        gpu.matrix.multiply_matrix(rig.matrix_world)
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        for width, color in ((5.0, (0.24, 0.02, 0.01, 1.0)), (2.5, (1.0, 0.22, 0.04, 1.0))):
            shader.uniform_float("lineWidth", width)
            shader.uniform_float("color", color)
            batch.draw(shader)


def register():
    global _draw_handle
    if not bpy.app.background:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")


def unregister():
    global _draw_handle
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        _draw_handle = None
