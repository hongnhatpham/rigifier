"""Spot stretched edges, opening seams and pieces crossing through each other."""

from __future__ import annotations

from heapq import nlargest

import bpy
import numpy as np
from mathutils import Vector, geometry
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import motion, pipeline, skeleton, skin

MAX_LINES = 256
STRETCH = 3.0
MIN_SPAN = 0.004  # ignore sub-pixel edges at a typical full-body view
CLIP = .008
NEIGHBOURHOOD = .15  # ignore distant body parts meeting in a test pose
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


def _inside_box(points, lo, hi):
    inside = np.ones(len(points), bool)
    for axis in range(3):
        inside &= (points[:, axis] >= lo[axis]) & (points[:, axis] <= hi[axis])
    return inside


def _contacts(points, edges, height):
    """Match split vertices exactly. For loose layers, allow sliding along either surface."""
    if not len(points):
        return np.empty((0, 2), int), np.empty((0, 3), int), np.empty(0, int)
    grid = np.rint((points - points.min(0)) / (1e-5 * height)).astype(np.int64)
    order = np.lexsort(grid.T)
    same = np.flatnonzero((grid[order[1:]] == grid[order[:-1]]).all(1))
    twins = np.column_stack((order[same], order[same + 1]))
    piece = skin._groups(len(points), np.vstack((edges, twins))).ravel()
    pairs, nearby = [], []
    if piece.min() != piece.max():
        sites = np.delete(order, same + 1)
        largest = np.bincount(piece).argmax()
        other = sites[piece[sites] != largest]
        if len(other) < len(sites) // 2:
            p = points[other]
            radius = .013 * height
            sites = sites[_inside_box(points, p.min(0) - radius, p.max(0) + radius)[sites]]
        tree = KDTree(len(sites))
        for i in sites:
            tree.insert(points[i], int(i))
        tree.balance()
        for i in other:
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
    return np.vstack((twins, np.array(pairs, int).reshape(-1, 2))), np.array(nearby, int).reshape(-1, 3), piece


def _shells(rest, triangles, piece, height):
    if not len(triangles):
        return
    owner = piece[triangles[:, 0]]
    order = owner.argsort(kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(owner[order])) + 1):
        k = owner[group[0]]
        if len(group) > len(triangles) // 2:
            # Keep only the part of a dense body that could meet another layer.
            other = rest[piece != k]
            pad = NEIGHBOURHOOD * height
            near = _inside_box(rest, other.min(0) - pad, other.max(0) + pad)
            group = group[near[triangles[group]].any(1)]
        vertices, faces = np.unique(triangles[group], return_inverse=True)
        if len(vertices) < 4 or np.linalg.norm(np.ptp(rest[vertices], axis=0)) < 4 * CLIP * height:
            continue
        yield k, vertices, faces.reshape(-1, 3), {}


def _enclosed(tree, point):
    """Ray exits agree on winding even when a mirrored mesh has inward normals."""
    exits = 0
    for axis in range(3):
        for sign in (1, -1):
            ray = Vector()
            ray[axis] = sign
            _, normal, _, _ = tree.ray_cast(point, ray)
            if normal is not None:
                exits += 1 if normal[axis] * sign > 0 else -1
        if abs(exits) < 2 * axis + 1:
            return False
    return True


def _clipping(rest, posed, piece, shells, height):
    """Check local crossings, excluding linings and already intersecting parts."""
    depth = CLIP * height
    for k, vertices, faces, outside in shells:
        points = posed[vertices]
        lo, hi = points.min(0) + depth, points.max(0) - depth
        candidates = np.flatnonzero((piece != k) & _inside_box(posed, lo, hi))
        if not len(candidates):
            continue
        polygons = faces.tolist()
        tree = BVHTree.FromPolygons(points.tolist(), polygons, all_triangles=True)
        base = None
        for i in candidates:
            point = Vector(posed[i])
            near, normal, face, dist = tree.find_nearest(point)
            if near is None or dist < depth or not _enclosed(tree, point):
                continue
            original = Vector(rest[i])
            tri = vertices[faces[face]]
            a, b, c = map(Vector, rest[tri])
            contact = geometry.barycentric_transform(near, *map(Vector, posed[tri]), a, b, c)
            delta = original - contact
            if delta.length > NEIGHBOURHOOD * height:
                continue
            side = (point - near).dot(normal)
            if (abs(delta.length - dist) < MIN_SPAN * height
                    and delta.dot(geometry.normal(a, b, c)) * side >= 0):
                continue
            if i not in outside:
                if base is None:
                    base = BVHTree.FromPolygons(rest[vertices].tolist(), polygons, all_triangles=True)
                old, axis, _, _ = base.find_nearest(original)
                outside[i] = (original - old).dot(axis) if old is not None and not _enclosed(base, original) else 0.
            if outside[i] * side < 0:
                yield dist, i, (point, near), tri


def _distances(points, pairs, nearby):
    widths = np.repeat(_lengths(points, pairs), 2)
    np.minimum.at(widths, nearby[:, 0], _lengths(points, nearby[:, 1:]))
    return widths.reshape(-1, 2)


def _joint(rig, point, pins=()):
    bones = (b for b in rig.data.bones if b.use_deform and b.get(skeleton.ROLE) != "root"
             and not skeleton.helper(str(b.get(skeleton.ROLE, ""))) and not b.get("rf_stub")
             and (not pins or b.name in pins))
    bone = min(bones, key=lambda b: (b.head_local - point).length_squared, default=None)
    return bone.name if bone else ""


def _carrier(rig, rest, dg, index):
    """Find the path from the strongest influence back to the root."""
    for ob, (_, _, _, rows) in rest.items():
        if index >= rows.stop:
            continue
        ev = ob.evaluated_get(dg)
        weights = ev.data.vertices[int(index - rows.start)].groups
        path = set()
        for group in sorted(weights, key=lambda g: -g.weight):
            if group.group >= len(ev.vertex_groups):
                continue
            bone = rig.data.bones.get(ev.vertex_groups[group.group].name)
            if bone and bone.use_deform:
                while bone:
                    path.add(bone.name)
                    bone = bone.parent
                break
        return ob.name, path


def joint_label(name):
    base, _, side = name.partition(".")
    label = {"upperarm": "shoulder", "forearm": "elbow", "hand": "wrist", "thigh": "hip",
             "shin": "knee", "foot": "ankle"}.get(base, base.split("_0")[0].replace("_", " "))
    return ({"L": "Left ", "R": "Right "}.get(side, "") + label).capitalize()


def samples(state, kind):
    end = state["checks"][kind]
    return {100: end, **{int(p): hit for p, hit in end.get("between", {}).items()}}


def peak(steps):
    return max(steps, key=lambda p: (steps[p]["span"], steps[p]["checked"]))


def scan(context, rig, *, bends=False):
    """Compare the same edges and contacts from rest to each pose."""
    meshes = [ob for ob in pipeline.skinned_meshes(rig) if ob.visible_get()]
    if not meshes:
        raise RuntimeError("Show the character's meshes to check their skin")
    motion.hold(context, rig, "rest")
    amounts = (100, 25, 50, 75) if bends else (100,)
    targets = [(kind, p) for kind in motion.TEST_POSES for p in amounts]
    wm = context.window_manager
    wm.progress_begin(0, len(targets))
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
        pairs, nearby, piece = _contacts(origin, np.vstack(all_edges), height)
        shells = []
        if len(piece) and piece.min() != piece.max():
            faces = []
            for ob, (_, _, _, rows) in rest.items():
                mesh = ob.evaluated_get(dg).data
                triangles = np.empty((len(mesh.loop_triangles), 3), np.int32)
                mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
                faces.append(triangles + rows.start)
            shells = list(_shells(origin, np.vstack(faces), piece, height))
        initial = _distances(origin, pairs, nearby)
        centres = motion.rest_faces(context, rig, meshes)
        surface = np.empty_like(origin)
        results = {}
        for index, (kind, percent) in enumerate(targets):
            wm.progress_update(index)
            motion.hold(context, rig, kind, percent)
            worst, span, count, skipped = 0.0, 0.0, 0, 0
            joint, lines = "", []
            for ob, (points, edges, lengths, rows) in rest.items():
                posed, now = _surface(ob, dg, inv)
                if not len(edges) or len(points) != len(posed) or not np.array_equal(edges, now):
                    skipped += 1
                    centres.pop(ob, None)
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
            clips = nlargest(MAX_LINES, _clipping(origin, surface, piece, shells, height), key=lambda row: row[0])
            if clips:
                depth, i, (_, point), tri = clips[0]
                j = tri[np.linalg.norm(surface[tri] - point, axis=1).argmin()]
                source, a = _carrier(rig, rest, dg, i)
                target, b = _carrier(rig, rest, dg, j)
                hit["clip"] = depth / height
                hit["clip_mesh"] = source
                hit["clip_target"] = target
                if depth > hit["span"]:
                    hit["primary_clip"] = True
                    pins = (a ^ b).intersection(skeleton.PINS) if a and b else ()
                    hit["joint"] = _joint(rig, Vector(origin[i]), pins)
                    hit["span"] = depth
                lines.extend((d, line) for d, _, line, _ in clips)
            if kind in ("arms_up", "reach"):
                overlap = motion.arm_overlap(context, rig, centres, chest=kind == "reach")
                if overlap:
                    hit["overlap"] = "".join(sorted({name[-1] for name in overlap}))
                    if not hit["joint"]:
                        hit["joint"] = ("upperarm." if kind == "arms_up" else "forearm.") + hit["overlap"][0]
                    for a, b in overlap.values():
                        lines.append(((a - b).length, (a, b)))
                        hit["span"] = max(hit["span"], (a - b).length)
            if lines:
                hit["lines"] = np.array([v for _, v in sorted(lines, key=lambda x: -x[0])[:MAX_LINES]]).ravel().tolist()
            if percent == 100:
                results[kind] = hit
            else:
                results[kind].setdefault("between", {})[str(percent)] = hit
        state = rig[motion.STATE]
        state["checks"] = results

        def priority(kind):
            steps = samples(state, kind)
            worst = steps[peak(steps)]
            missed = worst["span"] > 0 and steps[100]["span"] == 0
            return missed, worst["span"], worst["checked"]

        first = max(results, key=priority)
        motion.hold(context, rig, first, peak(samples(state, first)))
    except Exception:
        motion.stop(context, rig)
        raise
    finally:
        wm.progress_end()


def current(rig):
    state = rig.get(motion.STATE, {})
    kind = state.get("pose_name", "")
    if kind in state.get("checks", {}):
        return samples(state, kind).get(state.get("percent", 100))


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
