"""Apply joint edits from the original bind, keeping painted skin and rigid parts intact."""

from __future__ import annotations

import json
import time

import numpy as np

from . import bind, fit, folds, seams, skin, surface
from .skeleton import ROLE, helper

STRUCTURAL_MOVE = 0.12


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _joint_axis(a_p, a_c):
    """Smooth unit axis through a joint (continuous everywhere in R^3)."""
    ax = a_p + a_c
    n = float(np.linalg.norm(ax))
    return ax / n if n > 0.25 else a_c


def _carriers(rig, names):
    """Twist and swing divide a limb's weights but belong to the same side of its joints."""
    by_role = {rig.data.bones[name].get(ROLE, name): i for i, name in enumerate(names)}
    carrier = np.arange(len(names))
    for role, i in by_role.items():
        part, _, side = role.partition(".")
        if part in ("forearm_twist", "upperarm_swing", "upperarm_twist"):
            carrier[i] = by_role.get(part.partition("_")[0] + "." + side, i)
    return carrier


def _attachments(W, V, T, piece, stiff, pivots, protected, parts, inv, carrier, owners):
    """Refit an accessory when the joint crosses it and the underlying skin changes sides."""
    if not pivots or not stiff.any():
        return
    groups = piece.copy()
    for _, off, count in parts:
        rows = inv[off:off + count]
        if len(rows) and stiff[rows].all() and np.ptp(owners[rows]) == 0:
            groups[rows] = groups[rows[0]]  # Treat a chain carried by one bone as a single object.
    free = stiff & ~np.isin(groups, groups[protected])
    picks = []
    for group in np.unique(groups[free]):
        rows = np.flatnonzero(groups == group)
        owner = owners[rows[0]]
        for a, b, h0, t0, h1, t1 in pivots:
            if owner not in (a, b):
                continue
            sign = 1 if owner == a else -1
            if (sign * ((V[rows] - h0) @ (t0 - h0)) < 0).all() and (
                    sign * ((V[rows] - h1) @ (t1 - h1)) > 0).all():
                picks.append((rows, b if owner == a else a))
    if not picks:
        return
    surface = T[~stiff[T[:, 0]]]
    if not len(surface):
        return
    points = np.concatenate([V[rows] for rows, _ in picks])
    support = skin.transfer(V, surface, W, points)
    start = 0
    for rows, bone in picks:
        weights = support[start:start + len(rows)].sum(0)
        if weights.any() and np.bincount(carrier, weights).argmax() == bone:
            W[rows] = 0.
            W[rows, np.argmax(weights * (carrier == bone))] = 1.
        start += len(rows)


def _advect(V, edges, rows, mass, fraction, axis, offset, height):
    """Carry a blend along the surface. Only a connected edge can carry weight across a fold."""
    inside = np.zeros(len(V), bool)
    inside[rows] = True
    a, b = edges.T
    near = (inside[a] | inside[b]) & (mass[a] > 0.02) & (mass[b] > 0.02)
    a, b = a[near], b[near]
    src, dst = np.r_[a, b], np.r_[b, a]
    selected = inside[src]
    src, dst = src[selected], dst[selected]
    if not len(src):
        return fraction[rows]
    step = np.zeros(len(V))
    step[rows] = offset
    direction = V[dst] - V[src]
    length = np.maximum(np.linalg.norm(direction, axis=1), 0.002 * height)
    along = direction @ axis
    weight = np.maximum(np.sign(step[src]) * along / length, 0.0) ** 2 * np.minimum(mass[src], mass[dst])
    total = np.maximum(np.bincount(src, weight, minlength=len(V)), 1e-12)
    travel = np.bincount(src, weight * np.abs(along), minlength=len(V)) / total
    # Substeps keep the interpolation bounded even when a joint moves several edge lengths.
    count = min(20, max(2, 2 * int(np.ceil(np.max(np.abs(offset)) / np.median(length)))))
    share = np.minimum(1.0, np.abs(step[src]) / (np.maximum(travel[src], 1e-9) * count))
    share *= weight / total[src]
    field = fraction.copy()
    for _ in range(count):
        field += np.bincount(src, (field[dst] - field[src]) * share, minlength=len(V))
    return field[rows]


def _pullback_joint(W, V, edges, active_mask, pi, p_cols, ci, c_cols,
                    ph0, ph1, pt1, h0, t0, h1, t1, H, is_hip, is_shoulder, side_sign, cx):
    """Shift the existing crease from its original joint to the new one."""
    j_shift = float(np.linalg.norm(h1 - h0))
    if j_shift <= 0.002 * H:
        return False, None

    a_c1 = _unit(t1 - h1)
    if is_hip:
        a_p1 = a_c1
    elif is_shoulder:
        a_p1 = _unit(h1 - ph1)
    else:
        a_p1 = _unit(pt1 - ph1)
    ax = _joint_axis(a_p1, a_c1)

    Lc_old = max(float((t0 - h0) @ ax), 0.04 * H)
    Lc_new = max(float((t1 - h1) @ ax), 0.04 * H)
    if is_hip:
        Lp_old = max(0.75 * Lc_old, 0.12 * H)
        Lp_new = Lp_old
    else:
        Lp_old = max(float((h0 - ph0) @ ax), 0.04 * H)
        Lp_new = max(float((h1 - ph1) @ ax), 0.04 * H)
    ds = float((h1 - h0) @ ax)
    if abs(ds) <= 0.001 * H and abs(Lc_new - Lc_old) <= 0.002 * H and abs(Lp_new - Lp_old) <= 0.002 * H:
        return False, None

    w_p = W[:, p_cols].sum(axis=1)
    w_c = W[:, c_cols].sum(axis=1)
    mass_pc = w_p + w_c
    L_ref = max(Lc_new, Lp_new, 0.08 * H)
    near_j = (np.linalg.norm(V - h1, axis=1) <= 1.25 * L_ref) | (np.linalg.norm(V - h0, axis=1) <= 1.25 * L_ref)
    sel_mask = active_mask & (mass_pc > 0.05) & near_j
    if is_hip and side_sign != 0:
        sel_mask &= (((V[:, 0] - cx) * side_sign > -0.025 * H) | (w_c > 0.02))
    elif is_shoulder and side_sign != 0:
        sel_mask &= (((V[:, 0] - cx) * side_sign > -0.02 * H) | (w_c > 0.01))
    sel = np.flatnonzero(sel_mask)
    if len(sel) < 8:
        return False, None

    P_sel = V[sel]
    fraction = w_c / np.maximum(mass_pc, 1e-12)
    f_old = fraction[sel]
    rel_old = P_sel - h0
    rel_new = P_sel - h1
    s_old = rel_old @ ax
    s_new = rel_new @ ax

    # Piecewise-smooth Hermite diffeomorphism phi(s_new) mapping [-Lp_new, 0, Lc_new] -> [-Lp_old, 0, Lc_old]
    # with unit slope at s_new = 0 (exact joint-center tracking and preserved blend width).
    s_query = s_new.copy()
    pos_m = s_new >= 0.0
    if pos_m.any():
        u = np.clip(s_new[pos_m] / Lc_new, 0.0, 1.0)
        dL = np.clip(Lc_old - Lc_new, -0.55 * Lc_new, 0.55 * Lc_new)
        s_query[pos_m] = s_new[pos_m] + dL * (3.0 * u * u - 2.0 * u * u * u)
    neg_m = ~pos_m
    if neg_m.any():
        u = np.clip(-s_new[neg_m] / Lp_new, 0.0, 1.0)
        dL = np.clip(Lp_old - Lp_new, -0.55 * Lp_new, 0.55 * Lp_new)
        s_query[neg_m] = s_new[neg_m] - dL * (3.0 * u * u - 2.0 * u * u * u)

    perp_r = np.linalg.norm(rel_old - s_old[:, None] * ax[None, :], axis=1)
    pulled = _advect(V, edges, sel, mass_pc, fraction, ax, s_query - s_old, H)
    t_rad = np.clip(1.0 - np.maximum(perp_r - 0.65 * L_ref, 0.0) / (0.35 * L_ref), 0.0, 1.0)
    ax_end = np.where(s_new >= 0.0, np.abs(s_new) / Lc_new, np.abs(s_new) / Lp_new)
    t_ax = np.clip(1.0 - np.maximum(ax_end - 0.50, 0.0) / 0.30, 0.0, 1.0)
    taper = t_rad * t_ax * np.clip(mass_pc[sel] / 0.4, 0.0, 1.0)
    if is_hip and side_sign != 0:
        # Keep the crotch midline anchored to pelvis so left/right hip pullbacks never split the seam.
        t_crotch = np.clip(((P_sel[:, 0] - cx) * side_sign - 0.012 * H) / max(0.043 * H, 1e-6), 0.0, 1.0)
        taper = taper * t_crotch
    f_new = np.clip(f_old + taper * (pulled - f_old), 0.0, 1.0)

    scale_p = np.where(w_p[sel] > 1e-6, (mass_pc[sel] * (1.0 - f_new)) / np.maximum(w_p[sel], 1e-12), 0.0)
    scale_c = np.where(w_c[sel] > 1e-6, (mass_pc[sel] * f_new) / np.maximum(w_c[sel], 1e-12), 0.0)
    for pc_i in p_cols:
        if pc_i == pi:
            W[sel, pc_i] = np.where(w_p[sel] > 1e-6, W[sel, pc_i] * scale_p, mass_pc[sel] * (1.0 - f_new))
        else:
            W[sel, pc_i] = W[sel, pc_i] * scale_p
    for cc_i in c_cols:
        if cc_i == ci:
            W[sel, cc_i] = np.where(w_c[sel] > 1e-6, W[sel, cc_i] * scale_c, mass_pc[sel] * f_new)
        else:
            W[sel, cc_i] = W[sel, cc_i] * scale_c

    changed = (np.abs(f_new - f_old) > 0.01) & (f_new > 0.01) & (f_new < 0.99)
    band = np.zeros(len(V), dtype=bool)
    band[sel[changed]] = True
    return True, band


def repin_weights(context, rig, objects, names, old_W, old_jpos, max_influences=4):
    """Move the bind along the surface, taking layers and helpers with it.
    Returns (handled: bool, lines: list[str]). When handled is False, caller falls back to skin.skin()."""
    t0 = time.time()
    H = max(float(rig.get("rf_height", 1.8)), 1e-6)
    mw_rig = np.array(rig.matrix_world)
    idx = {nm: i for i, nm in enumerate(names)}

    if bind.JOINTS not in rig:
        # Legacy one-click rigs used view-layer order, without recording the order in the file.
        order = {ob: i for i, ob in enumerate(context.view_layer.objects)}
        objects = sorted(objects, key=lambda ob: order.get(ob, len(order)))
    current = old_W
    edit = bind.Edit(rig, objects, names, old_jpos, current)
    old_jpos, old_W = edit.joints, edit.base

    def finish(lines):
        edit.record(objects, names)
        rig["rf_max_weights"] = int(max_influences)
        rig["rf_jpos"] = {b.name: [*b.head_local, *b.tail_local] for b in rig.data.bones if b.use_deform}
        if edit.kept:
            lines.append("Kept existing weights on " + ", ".join(edit.kept) + ". Use Re-skin to replace them.")
        return True, lines

    def write(ob, W):
        over = np.count_nonzero(W, axis=1) > max_influences
        if over.any():
            W = W.copy()
            W[over] = skin.clean(W[over], max_influences, floor=0.)
        keep = edit.paint[ob.name] | (W == current[ob.name]).all(1)
        skin._write(ob, W, names, keep, max_influences, rig, saved=old_W[ob.name])
        skin._hook(ob, rig)

    old_h = np.zeros((len(names), 3), dtype=np.float64)
    old_t = np.zeros((len(names), 3), dtype=np.float64)
    new_h = np.zeros((len(names), 3), dtype=np.float64)
    new_t = np.zeros((len(names), 3), dtype=np.float64)
    max_move = 0.0
    for i, nm in enumerate(names):
        b = rig.data.bones.get(nm)
        if b is None:
            return False, []
        nh = mw_rig[:3, :3] @ np.array(b.head_local, dtype=np.float64) + mw_rig[:3, 3]
        nt = mw_rig[:3, :3] @ np.array(b.tail_local, dtype=np.float64) + mw_rig[:3, 3]
        op = old_jpos.get(nm)
        if op is None:
            # Newly added/user bone without prior snapshot: treat as stationary instead of aborting repin.
            oh, ot = nh.copy(), nt.copy()
        else:
            oh = mw_rig[:3, :3] @ np.array(op[:3], dtype=np.float64) + mw_rig[:3, 3]
            ot = mw_rig[:3, :3] @ np.array(op[3:], dtype=np.float64) + mw_rig[:3, 3]
        old_h[i], old_t[i], new_h[i], new_t[i] = oh, ot, nh, nt
        mv = max(float(np.linalg.norm(nh - oh)), float(np.linalg.norm(nt - ot))) / H
        max_move = max(max_move, mv)

    if max_move <= 1e-5:
        for ob in objects:
            write(ob, old_W[ob.name])
        return finish(["repin: joints at original positions, weights restored"])

    plan_text = rig.get("rf_skin_plan", "{}")
    try:
        parsed_plan = json.loads(plan_text)
    except (TypeError, ValueError):
        parsed_plan = {}
    if max_move >= STRUCTURAL_MOVE:
        plates = parsed_plan.get("plated_pcs")
        frozen = {"plated_pcs": plates} if plates else None
        try:
            lines = skin.skin(context, rig, objects, max_influences=max_influences, frozen_plan=frozen, edit=edit)
        finally:
            rig["rf_skin_plan"] = plan_text
        return finish(lines + [f"repinned via full solve (move {max_move:.1%} H) in {time.time() - t0:.1f} s"])

    hanging_pre = False
    for s in ("L", "R"):
        ui = idx.get(f"upperarm.{s}")
        if ui is not None:
            du = new_t[ui] - new_h[ui]
            Lu = max(float(np.linalg.norm(du)), 1e-12)
            if float(np.degrees(np.arcsin(np.clip(-du[2] / Lu, -1.0, 1.0)))) > 65.0:
                hanging_pre = True
    if ((hanging_pre or max_move >= 0.05)
            and not parsed_plan.get("coarse", True) and int(parsed_plan.get("n_pieces", 99)) <= 8):
        lines = skin.skin(context, rig, objects, max_influences=max_influences, frozen_plan=parsed_plan, edit=edit)
        return finish(lines + [f"repinned via unified ARAP solve (move {max_move:.1%} H) in {time.time() - t0:.1f} s"])

    parts_list, Vs, Ts, Wos, offset = [], [], [], [], 0
    for ob in objects:
        me = ob.data
        nv = len(me.vertices)
        if nv == 0:
            continue
        Wo = old_W.get(ob.name)
        if Wo is None or len(Wo) != nv or Wo.shape[1] != len(names):
            return False, []
        V = skin._original_verts(ob)
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if nt:
            tri = np.empty(nt * 3, dtype=np.int64)
            me.loop_triangles.foreach_get("vertices", tri)
            T = tri.reshape(nt, 3)
            if ob.matrix_world.determinant() < 0:
                T = T[:, ::-1]
            Ts.append(T + offset)
        parts_list.append((ob, offset, nv))
        Vs.append(V)
        Wos.append(Wo)
        offset += nv
    if not Vs or not Ts:
        return False, []

    Vall = np.concatenate(Vs)
    Tall = np.concatenate(Ts)
    Wall_o = np.concatenate(Wos)
    Vw, Tw, inv, ok = skin.weld(Vall, Tall, 1e-4 * H, only=skin.borders(len(Vall), Tall))
    Tw = Tw[ok]

    W = np.zeros((len(Vw), len(names)), dtype=np.float64)
    cnt = np.bincount(inv, minlength=len(Vw)).astype(np.float64)[:, None]
    for j in range(len(names)):
        W[:, j] = np.bincount(inv, weights=Wall_o[:, j], minlength=len(Vw))
    W /= np.maximum(cnt, 1.0)

    piece = skin.islands(context, Vw, Tw)
    if rig.get("rf_plate_bind"):
        from . import hinges
        if hinges.bind(W, rig, names, Vw, piece, H, max_influences, reference=old_jpos):
            for ob, off, count in parts_list:
                write(ob, W[inv[off:off + count]])
            return finish(["Rigid panels attached to the adjusted skeleton"])
    stiff = np.zeros(len(Vw), dtype=bool)
    carrier = _carriers(rig, names)
    columns = [np.flatnonzero(carrier == j).tolist() or [j] for j in range(len(names))]
    owners = carrier[W.argmax(axis=1)]
    for pc in np.unique(piece):
        rows = np.flatnonzero(piece == pc)
        owner = owners[rows[0]]
        if np.all(owners[rows] == owner) and W[np.ix_(rows, columns[owner])].sum(1).min() > .985:
            stiff[rows] = True

    layer_mask = np.zeros(len(Vw), dtype=bool)
    body_mask = np.zeros(len(Vw), dtype=bool)
    if (parsed_plan.get("n_pieces") == len(np.unique(piece))
            and skin.mesh_matches([ob for ob in objects if len(ob.data.vertices)], parsed_plan.get("mesh_key"))):
        layers = set(parsed_plan.get("layers", ()))
        holders = set(parsed_plan.get("holders", ())) - layers
        if layers and holders:
            layer_mask = np.isin(piece, list(layers)) & ~stiff
            body_mask = np.isin(piece, list(holders))
    active_mask = ~stiff & ~layer_mask
    W_base_w = W.copy()

    edges = fit._edges(Tw)
    pelv_i = idx.get("pelvis")
    cx = float(new_h[pelv_i, 0]) if pelv_i is not None else 0.0

    # Helpers keep their share of each carrier bone.
    moved_band = np.zeros(len(Vw), dtype=bool)
    moved_hips = False
    pivots = []
    for ci, cname in enumerate(names):
        b = rig.data.bones.get(cname)
        if b is None or b.parent is None or helper(str(b.get(ROLE, ""))):
            continue
        p = b.parent
        while p is not None and p.name not in idx:
            p = p.parent
        if p is None:
            continue
        pi = idx[p.name]
        if np.linalg.norm(new_h[ci] - old_h[ci]) > 1e-5 * H:
            pivots.append((pi, ci, old_h[ci], old_t[ci], new_h[ci], new_t[ci]))
        is_hip = cname.startswith("thigh.")
        is_shoulder = cname.startswith("upperarm.")
        side_sign = 1 if cname.endswith(".L") else (-1 if cname.endswith(".R") else 0)
        p_cols = columns[pi].copy()
        c_cols = columns[ci]
        if is_shoulder:
            for sp in ("spine_03", "spine_02"):
                if sp in idx and idx[sp] not in p_cols:
                    p_cols.append(idx[sp])

        did, band = _pullback_joint(
            W, Vw, edges, active_mask, pi, p_cols, ci, c_cols,
            old_h[pi], new_h[pi], new_t[pi],
            old_h[ci], old_t[ci], new_h[ci], new_t[ci],
            H, is_hip, is_shoulder, side_sign, cx,
        )
        if did:
            if band is not None:
                moved_band |= band
            if is_hip:
                moved_hips = True

    def _repin_extra_poses(sk):
        r = sk.role
        extra = []
        for s in ("L", "R"):
            t = r.get(f"thigh.{s}")
            if t is not None:
                extra.append({t: fit._turn(sk, t, 2, 65, fit._outward(sk, t))})
        return extra

    def _sync_layers():
        if not body_mask.any():
            return
        if layer_mask.any():
            bi = np.flatnonzero(body_mask)
            remap = np.full(len(Vw), -1, dtype=np.int64)
            remap[bi] = np.arange(len(bi))
            Tb_loc = remap[Tw[body_mask[Tw[:, 0]]]]
            if len(Tb_loc):
                li = np.flatnonzero(layer_mask)
                dW_body = W[bi] - W_base_w[bi]
                dW_lay = skin.transfer(Vw[bi], Tb_loc, dW_body, Vw[li])
                moved = np.abs(dW_lay).sum(1) > 1e-7
                W[li[moved]] = np.maximum(W_base_w[li[moved]] + dW_lay[moved], 0.0)

    def limit():
        changed = (np.abs(W - W_base_w).sum(1) > 1e-6) & ~stiff
        if changed.any():
            W[changed] = skin.clean(W[changed], max_influences, floor=0.0)
        W[~changed] = W_base_w[~changed]

    is_humanoid = "pelvis" in idx and "upperarm.L" in idx
    if is_humanoid:
        segs_now = skin._bone_segments(rig, names)
        has_hanging_arms = False
        for s in ("L", "R"):
            ui = idx.get(f"upperarm.{s}")
            if ui is not None:
                du = segs_now[ui][1] - segs_now[ui][0]
                Lu = max(float(np.linalg.norm(du)), 1e-12)
                if float(np.degrees(np.arcsin(np.clip(-du[2] / Lu, -1.0, 1.0)))) > 40.0:
                    has_hanging_arms = True
        gown = np.zeros(len(Vw), dtype=bool)
        refit_skirt = "skirt_front_01" in idx and any(
            np.linalg.norm(new_h[j] - old_h[j]) + np.linalg.norm(new_t[j] - old_t[j]) > 1e-6 * H
            for n, j in idx.items() if n.startswith(("thigh.", "shin.", "skirt_")))
        if moved_hips or refit_skirt:
            fixed = stiff if refit_skirt else stiff | layer_mask
            gown = skin._gown_blend(W, Vw, Tw, piece, rig, names, H, fixed)
        # Smoothly cap residual parent/neighbor bleed across u in (0.30, 0.78) of moved limbs
        # ONLY on limbs where a shifted joint actually stranded stale bleed (leaving clean limbs untouched).
        moved_limbs = []
        for kind in ("upperarm", "forearm", "thigh", "shin"):
            for s in ("L", "R"):
                bn = f"{kind}.{s}"
                ji = idx.get(bn)
                if ji is None:
                    continue
                if (np.linalg.norm(new_h[ji] - old_h[ji]) > 0.005 * H
                        or np.linalg.norm(new_t[ji] - old_t[ji]) > 0.005 * H):
                    moved_limbs.append((kind, s, ji))
        capped_verts = np.zeros(len(Vw), dtype=bool)
        if moved_limbs:
            nb_all = skin.nearest_bone(Vw, segs_now)
            for kind, s, ji in moved_limbs:
                h, t = segs_now[ji]
                d = t - h
                L = max(float(np.linalg.norm(d)), 1e-12)
                L2 = L * L
                u = ((Vw - h) @ d) / L2
                if kind == "upperarm":
                    hang_deg = float(np.degrees(np.arcsin(np.clip(-d[2] / L, -1.0, 1.0))))
                    if hang_deg > 48.0:
                        continue
                    grp = [ji] + [idx[f"{g}.{s}"] for g in ("upperarm_swing", "upperarm_twist") if f"{g}.{s}" in idx]
                    bleed = np.array([n.partition(".")[0].split("_0")[0] in ("clavicle", "spine", "pelvis", "forearm", "forearm_twist", "hand", "thumb", "index", "middle", "ring", "pinky") for n in names])
                    trig, floor_cap = 0.12, 0.06
                elif kind == "forearm":
                    grp = [ji] + [idx[f"{g}.{s}"] for g in ("forearm_twist",) if f"{g}.{s}" in idx]
                    bleed = np.array([n.partition(".")[0].split("_0")[0] in ("upperarm", "upperarm_swing", "upperarm_twist", "clavicle", "spine") for n in names])
                    trig, floor_cap = 0.08, 0.03
                elif kind == "thigh":
                    grp = [ji]
                    bleed = np.array([n.partition(".")[0].split("_0")[0] in ("pelvis", "spine", "shin") for n in names])
                    trig, floor_cap = 0.25, 0.06
                else:
                    grp = [ji]
                    bleed = np.array([n.partition(".")[0].split("_0")[0] in ("thigh", "pelvis") for n in names])
                    trig, floor_cap = 1. - skin.CORE, 0.08
                has_own = W[:, grp].sum(1) >= 0.05
                u_core = (u > 0.35) & (u < 0.75)
                core_chk = active_mask & ~gown & (nb_all == ji) & u_core & has_own
                if core_chk.sum() < 4:
                    continue
                bs_chk = W[np.ix_(np.flatnonzero(core_chk), bleed)].sum(1) / np.maximum(W[core_chk].sum(1), 1e-12)
                if float(np.percentile(bs_chk, 90)) <= trig:
                    continue
                u_band = (u > 0.28) & (u < 0.82)
                cand = active_mask & ~gown & (nb_all == ji) & u_band & has_own
                rc = np.flatnonzero(cand)
                f_lo = skin._smooth((u[rc] - 0.28) / 0.10)
                f_hi = skin._smooth((0.82 - u[rc]) / 0.08)
                f_mid = f_lo * f_hi
                cap_b = 1.0 - (1.0 - floor_cap) * f_mid
                Wr = W[rc]
                Sr = Wr.sum(1)
                bs = Wr[:, bleed].sum(1)
                over = bs > cap_b * Sr + 1e-6
                if over.any():
                    ro = rc[over]
                    Wo = W[ro]
                    sc = (cap_b[over] * Sr[over]) / np.maximum(bs[over], 1e-12)
                    mv = (Wo[:, bleed] * (1.0 - sc)[:, None]).sum(1)
                    Wo[:, bleed] *= sc[:, None]
                    Wo[:, ji] += mv
                    W[ro] = Wo
                    capped_verts[ro] = True
        lining_mask = None
        if len(Vw) <= 60000 and (moved_band.any() or capped_verts.any()):
            lining_mask = skin._linings(Vw, Tw, segs_now, H)
            if not lining_mask.any():
                lining_mask = None
            ease_zone = skin._rings(Tw, (moved_band | capped_verts) & active_mask, 6) & active_mask
            if ease_zone.any():
                fit.untear(Vw, Tw, W, rig, names, ease_zone, ignore_collapse=lining_mask)
            if moved_hips and "thigh.L" in idx and "thigh.R" in idx:
                hip_z = 0.5 * (new_h[idx["thigh.L"], 2] + new_h[idx["thigh.R"], 2])
                lower_m = ease_zone & (Vw[:, 2] < hip_z + 0.01 * H)
                if lower_m.any():
                    fit.untear(Vw, Tw, W, rig, names, lower_m, extra_poses=_repin_extra_poses,
                               ignore_collapse=lining_mask)
        _sync_layers()
        if layer_mask.any() and moved_hips and len(Vw) <= 60000 and "thigh.L" in idx and "thigh.R" in idx:
            hip_z = 0.5 * (new_h[idx["thigh.L"], 2] + new_h[idx["thigh.R"], 2])
            lay_lo = layer_mask & (Vw[:, 2] < hip_z + 0.01 * H)
            if lay_lo.any():
                fit.untear(Vw, Tw, W, rig, names, lay_lo,
                           extra_poses=_repin_extra_poses, ignore_collapse=lining_mask)
        skin._share_twins(W, Vw, piece, 1e-4 * H, names)
    limit()
    if is_humanoid and len(Vw) <= 60000:
        seed = (moved_band | capped_verts) & active_mask
        if seed.any():
            fix_z = skin._rings(Tw, seed, 4) & active_mask
            if fix_z.any():
                did_post = False
                for _ in range(2):
                    e2 = fit.untear(Vw, Tw, W, rig, names, fix_z,
                                    extra_poses=_repin_extra_poses if moved_hips else (),
                                    ignore_collapse=lining_mask, tear=2.75)
                    if not e2:
                        break
                    did_post = True
                    limit()
                # Final-resort heal for stubborn > 3.05x visible tears (>= 0.38% H) where a single
                # adjacent sliver triangle blocked collapse-guarded untear. Touches zero vertices
                # when no visible > 3.05x tear remains, so clean characters are completely untouched.
                e3 = fit.untear(Vw, Tw, W, rig, names, fix_z,
                                extra_poses=_repin_extra_poses if moved_hips else (),
                                max_influences=max_influences,
                                tear=3.0 if has_hanging_arms else 3.05,
                                allow_collapse=True,
                                min_len=0.0 if has_hanging_arms else 0.0038 * H)
                if e3:
                    did_post = True
                    limit()
                if did_post:
                    _sync_layers()
                    if layer_mask.any() and moved_hips and len(Vw) <= 60000 and "thigh.L" in idx and "thigh.R" in idx:
                        hip_z = 0.5 * (new_h[idx["thigh.L"], 2] + new_h[idx["thigh.R"], 2])
                        lay_lo = layer_mask & (Vw[:, 2] < hip_z + 0.01 * H)
                        if lay_lo.any():
                            fit.untear(Vw, Tw, W, rig, names, lay_lo,
                                       extra_poses=_repin_extra_poses,
                                       max_influences=max_influences,
                                       tear=3.0, allow_collapse=True,
                                       min_len=0.0 if has_hanging_arms else 0.0038 * H)
                    skin._share_twins(W, Vw, piece, 1e-4 * H, names)
                    limit()

    if is_humanoid:
        protected = np.zeros(len(W), bool)
        protected[inv[np.concatenate([edit.paint[ob.name] for ob, _, _ in parts_list])]] = True
        if rig.get("rf_trousers") and any(n.startswith("thigh.") and (
                not np.array_equal(new_h[i], old_h[i]) or not np.array_equal(new_t[i], old_t[i]))
                for n, i in idx.items()):
            surface.waistband(W, Vw, Tw, rig, names, piece, ~stiff, np.unique(piece[layer_mask]))
            limit()
        changed = np.abs(W - W_base_w).sum(1) > 1e-5
        # An unchanged blend can still fold around the new pivot.
        extra = np.zeros(len(W), bool)
        if len(W) <= 60000:
            displacement = np.linalg.norm(new_h - old_h, axis=1) + np.linalg.norm(new_t - old_t, axis=1)
            extra = (np.count_nonzero(W, axis=1) > 1) & (W[:, displacement > .001 * H].sum(1) > .25)
        if changed.any():
            zone = skin._rings(Tw, changed, 6, edges) & ~stiff
            fit.untear(Vw, Tw, W, rig, names, zone, tear=2.82, min_len=0.0036 * H,
                       max_influences=max_influences, allow_collapse=True, final=True)
            limit()
        if changed.any() or extra.any():
            patch = (skin._rings(Tw, changed, 3, edges) | extra) & ~stiff
            patch &= ~protected
            movable = patch.copy()
            if len(Vw) <= 60000:
                pairs = seams.contacts(Vw / H, piece, .0011)
                a, b = pairs.T
                shared = np.abs(W[a] - W[b]).sum(1) < .005
                movable[pairs[shared]] = False
            folds.ease(Vw, Tw, W, rig, names, H, movable, transported=True)
            limit()
            if len(Vw) <= 60000:
                seams.fasten(Vw, Tw, W, rig, names, piece, H, patch, max_influences, parts_list, inv, pairs)

        if gown.any():
            skin.drape(W, Vw, Tw, piece, rig, names, H, gown, ~stiff, max_influences)
        _attachments(W, Vw, Tw, piece, stiff, pivots, protected, parts_list, inv, carrier, owners)

    moved = (W != W_base_w).any(1)
    for ob, off, count in parts_list:
        rows = inv[off:off + count]
        changed = moved[rows]
        out = old_W[ob.name].copy()
        out[changed] = W[rows[changed]]
        write(ob, out)
    return finish(["Repinned weights via lockstep pullback", f"Updated skin in {time.time() - t0:.1f} s"])
