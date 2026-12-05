"""Lockstep C-infinity sigmoid pullback repin skinning for Apply Joints.

When the user adjusts joints and clicks Apply Joints:
  - Small/moderate joint edits (< 12% of height) keep the full 1-click skinning solution (all
    garment separations, contact bindings, shoulder-swing ARAP profiles, and rigid plates) and
    transport every moved parent-child joint's blend zone with a C-infinity sigmoid pullback
    applied identically to body AND overlying clothing so garments stay locked to skin.
  - A smooth surface-agreement gate (`|f_old - g_old|`) guarantees that adjacent non-limb
    surfaces (a ribcage beside a hanging arm, an opposite thigh, or a hand against the hip)
    never absorb weight from a moved joint across a gap.
  - Helper bones (`upperarm_swing`, `upperarm_twist`, `forearm_twist`) ride proportionally with
    their carrier bone so ARAP-fitted shoulder profiles stay intact; crotch bridging runs when
    hips move, twist ramps refresh on moved arms, and pose-guarded `fit.untear` catches any
    isolated edge tear.
  - Structural edits (>= 12% of height) fall back cleanly to a full fresh skin.skin() solve.
"""

from __future__ import annotations

import hashlib
import time
import uuid

import numpy as np

from . import fit, skin
from .skeleton import ROLE, helper

STRUCTURAL_MOVE = 0.12  # moves >= 12% of height fall back to a full fresh skin.skin() solve
_BASE_CACHE = {}  # (rig_uid, mkey, tuple(names)) -> (base_jpos, base_W, last_applied_W)


def _rig_uid(rig) -> str:
    """Stable per-rig identifier that survives rig renames."""
    uid = rig.get("rf_uid")
    if not isinstance(uid, str) or not uid:
        uid = uuid.uuid4().hex
        rig["rf_uid"] = uid
    return uid


def clear_base_cache(rig_or_id=None):
    """Clear cached 1-click base weights (called on fresh skin.skin())."""
    if rig_or_id is None:
        _BASE_CACHE.clear()
        return
    if isinstance(rig_or_id, str):
        keys = {rig_or_id}
    else:
        keys = {rig_or_id.name}
        uid = rig_or_id.get("rf_uid")
        if isinstance(uid, str) and uid:
            keys.add(uid)
    for k in [k for k in _BASE_CACHE if k[0] in keys]:
        del _BASE_CACHE[k]


def weights_digest(W_dict: dict) -> str:
    """Quantized SHA-1 digest of deform weight matrices (survives save/reload & rig renames)."""
    h = hashlib.sha1()
    for k in sorted(W_dict):
        arr = np.asarray(W_dict[k], dtype=np.float64)
        h.update(k.encode("utf-8"))
        h.update(np.round(arr * 50.0).astype(np.int16).tobytes())
    return h.hexdigest()


def record_digest(rig, objects, names) -> None:
    """Persist the current deform weight digest on `rig` so hand-painted edits are detected."""
    from . import pipeline as _pipeline
    cur = _pipeline._read_deform_weights(objects, names)
    rig["rf_w_digest"] = weights_digest(cur)


def _weights_edited(cur_W: dict, last_W: dict | None, tol: float = 0.015) -> bool:
    """True when the user modified weights on any mesh since the last Apply Joints write."""
    if not last_W or set(cur_W.keys()) != set(last_W.keys()):
        return True
    for k, Wc in cur_W.items():
        Wl = last_W.get(k)
        if Wl is None or Wc.shape != Wl.shape:
            return True
        if len(Wc) and float(np.max(np.abs(Wc - Wl))) > tol:
            return True
    return False


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _seg_dist(pt, h, t):
    d = t - h
    f = float(np.clip(((pt - h) @ d) / max(float(d @ d), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(pt - (h + f * d)))


def _joint_axis(a_p, a_c):
    """Smooth unit axis through a joint (continuous everywhere in R^3)."""
    ax = a_p + a_c
    n = float(np.linalg.norm(ax))
    return ax / n if n > 0.25 else a_c


def _pullback_joint(W, V, fit_mask, active_mask, pi, p_cols, ci, c_cols,
                    ph0, pt0, ph1, pt1, h0, t0, h1, t1, H, is_hip, is_shoulder, side_sign, cx,
                    w_sig_min=0.070):
    """C-infinity sigmoid pullback with surface-agreement gate for one moved joint."""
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
    f_old = w_c[sel] / np.maximum(mass_pc[sel], 1e-12)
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
    core = (perp_r <= 0.60 * L_ref) & fit_mask[sel]
    if core.sum() < 12:
        core = perp_r <= 0.60 * L_ref
    if core.sum() < 8:
        core = np.ones(len(sel), dtype=bool)

    # Fit C-infinity analytical sigmoid g(s) = 1 / (1 + exp(-(s - s0) / w_sig)) to the mesh's own blend band.
    blend_m = core & (f_old > 0.10) & (f_old < 0.90)
    if blend_m.sum() >= 4:
        bw = mass_pc[sel[blend_m]] * (4.0 * f_old[blend_m] * (1.0 - f_old[blend_m]))
        wsum = max(float(np.sum(bw)), 1e-12)
        s0 = float(np.sum(bw * s_old[blend_m]) / wsum)
        std_s = float(np.sqrt(np.sum(bw * (s_old[blend_m] - s0) ** 2) / wsum))
        # Gently widen minimum blend width on larger joint moves (> 2.5% H) so coarse meshes
        # don't fold into a sharp crease cliff when a joint shifts 3-5% of height.
        t_big = float(np.clip((j_shift / H - 0.025) / 0.010, 0.0, 1.0))
        w_sig = max(std_s, max(w_sig_min, 0.070 + 0.070 * t_big) * L_ref)
    else:
        s0 = 0.0
        w_sig = 0.095 * L_ref

    g_old = 1.0 / (1.0 + np.exp(-np.clip((s_old - s0) / w_sig, -20.0, 20.0)))
    g_new = 1.0 / (1.0 + np.exp(-np.clip((s_query - s0) / w_sig, -20.0, 20.0)))

    # Surface-agreement gate: adjacent non-limb surfaces (ribcage next to hanging arm, opposite thigh)
    # disagree strongly with g_old and stay protected from cross-gap weight bleed.
    w_surf = np.clip((0.35 - np.abs(f_old - g_old)) / 0.15, 0.0, 1.0)
    t_rad = np.clip(1.0 - np.maximum(perp_r - 0.65 * L_ref, 0.0) / (0.35 * L_ref), 0.0, 1.0)
    ax_end = np.where(s_new >= 0.0, np.abs(s_new) / Lc_new, np.abs(s_new) / Lp_new)
    t_ax = np.clip(1.0 - np.maximum(ax_end - 0.50, 0.0) / 0.30, 0.0, 1.0)
    taper = w_surf * t_rad * t_ax
    if is_hip and side_sign != 0:
        # Keep the crotch midline anchored to pelvis so left/right hip pullbacks never split the seam.
        t_crotch = np.clip(((P_sel[:, 0] - cx) * side_sign - 0.012 * H) / max(0.043 * H, 1e-6), 0.0, 1.0)
        taper = taper * t_crotch
    f_new = np.clip(f_old + taper * (g_new - g_old), 0.0, 1.0)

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
    """Apply Joints lockstep diffeomorphic weight transport.
    Returns (handled: bool, lines: list[str]). When handled is False, caller falls back to skin.skin()."""
    t0 = time.time()
    H = max(float(rig.get("rf_height", 1.8)), 1e-6)
    mw_rig = np.array(rig.matrix_world)
    idx = {nm: i for i, nm in enumerate(names)}

    # Keep a rename-proof base snapshot for exact move-and-back reversibility, while detecting any
    # hand-painted weight edits between two Apply Joints calls (even across save/reload or rename)
    # so user paint is never overwritten.
    uid = _rig_uid(rig)
    mkey = skin.mesh_key([ob for ob in objects if len(ob.data.vertices)])
    bkey = (uid, mkey, tuple(names))
    saved_dig = rig.get("rf_w_digest")
    cur_dig = weights_digest(old_W)
    user_painted = isinstance(saved_dig, str) and bool(saved_dig) and (cur_dig != saved_dig)
    if bkey in _BASE_CACHE:
        base_jpos, base_W, last_applied_W = _BASE_CACHE[bkey]
        if user_painted or _weights_edited(old_W, last_applied_W):
            user_painted = True
            base_jpos = {k: list(v) for k, v in old_jpos.items()}
            base_W = {k: v.copy() for k, v in old_W.items()}
            _BASE_CACHE[bkey] = (base_jpos, base_W, {k: v.copy() for k, v in old_W.items()})
    else:
        if len(_BASE_CACHE) >= 16:
            _BASE_CACHE.pop(next(iter(_BASE_CACHE)))
        base_jpos = {k: list(v) for k, v in old_jpos.items()}
        base_W = {k: v.copy() for k, v in old_W.items()}
        _BASE_CACHE[bkey] = (base_jpos, base_W, {k: v.copy() for k, v in old_W.items()})
    old_jpos = base_jpos
    old_W = base_W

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
        # Restoring original joints after an earlier edit restores the base weights bit-for-bit.
        applied = {}
        for ob in objects:
            Wo = old_W.get(ob.name)
            if Wo is not None and len(Wo) == len(ob.data.vertices):
                skin._write(ob, Wo, names, None, max_influences)
                skin._hook(ob, rig)
                applied[ob.name] = Wo.copy()
        _BASE_CACHE[bkey] = (base_jpos, base_W, applied)
        record_digest(rig, objects, names)
        rig["rf_jpos"] = {b.name: list(b.head_local) + list(b.tail_local) for b in rig.data.bones if b.use_deform}
        return True, ["repin: joints unchanged, weights kept"]
    if max_move >= STRUCTURAL_MOVE:
        clear_base_cache(rig)
        raw_plan = rig.get("rf_skin_plan")
        frozen = None
        if isinstance(raw_plan, str):
            import json as _json
            try:
                _sp = _json.loads(raw_plan)
                if _sp.get("plated_pcs"):
                    frozen = {"plated_pcs": _sp["plated_pcs"]}
            except Exception:
                pass
        lines = skin.skin(context, rig, objects, max_influences=max_influences, frozen_plan=frozen)
        rig["rf_jpos"] = {b.name: list(b.head_local) + list(b.tail_local) for b in rig.data.bones if b.use_deform}
        return True, list(lines) + [f"repinned via full solve (move {max_move:.1%} H) in {time.time() - t0:.1f} s"]

    raw_plan = rig.get("rf_skin_plan")
    parsed_plan = None
    if isinstance(raw_plan, str):
        import json as _json
        try:
            parsed_plan = _json.loads(raw_plan)
        except Exception:
            parsed_plan = None
    # Unpainted arms-down organic bodies (arms > 65 deg below horizontal, e.g.
    # male_realistic_arms_down and male_stylized_arms_down) and larger joint edits
    # (>= 5% of height, where axial pullback damps crease travel) route through unified
    # ARAP skin.solve(frozen_plan=...) so the skin refits cleanly around the moved joint;
    # smaller (< 5% H) T/A-pose edits stay on lockstep pullback so unmoved joints keep
    # 100% identical weights with zero crease drift.
    hanging_pre = False
    for s in ("L", "R"):
        ui = idx.get(f"upperarm.{s}")
        if ui is not None:
            du = new_t[ui] - new_h[ui]
            Lu = max(float(np.linalg.norm(du)), 1e-12)
            if float(np.degrees(np.arcsin(np.clip(-du[2] / Lu, -1.0, 1.0)))) > 65.0:
                hanging_pre = True
    if (not user_painted and (hanging_pre or max_move >= 0.05) and isinstance(parsed_plan, dict)
            and not parsed_plan.get("coarse", True) and int(parsed_plan.get("n_pieces", 99)) <= 8):
        lines = skin.skin(context, rig, objects, max_influences=max_influences, frozen_plan=parsed_plan)
        rig["rf_jpos"] = {b.name: list(b.head_local) + list(b.tail_local) for b in rig.data.bones if b.use_deform}
        return True, list(lines) + [f"repinned via unified ARAP solve (move {max_move:.1%} H) in {time.time() - t0:.1f} s"]

    parts_list, Vs, Ts, Wos, offset = [], [], [], [], 0
    for ob in objects:
        me = ob.data
        nv = len(me.vertices)
        if nv == 0:
            continue
        Wo = old_W.get(ob.name)
        if Wo is None or len(Wo) != nv or Wo.shape[1] != len(names):
            return False, []
        mw = np.array(ob.matrix_world)
        co = np.empty(nv * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        V = co.reshape(nv, 3) @ mw[:3, :3].T + mw[:3, 3]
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
    stiff = np.zeros(len(Vw), dtype=bool)
    rigid_pieces = {}  # pc -> (verts_idx, bone_idx, ext)
    for pc in np.unique(piece):
        m = np.flatnonzero(piece == pc)
        if len(m) == 0:
            continue
        row_max = W[m].max(axis=1)
        owners = W[m].argmax(axis=1)
        dom = int(np.bincount(owners).argmax())
        is_pure = float(row_max.min()) > 0.985 and np.all(owners == dom)
        is_plate = float(row_max.mean()) > 0.91 and float((owners == dom).mean()) > 0.91
        if is_pure or is_plate:
            ext = float(np.linalg.norm(Vw[m].max(axis=0) - Vw[m].min(axis=0)))
            if is_pure:
                stiff[m] = True
            if ext < 0.35 * H:
                rigid_pieces[int(pc)] = (m, dom, ext)

    non_stiff = ~stiff
    # Enforce frozen trunk/leg separation (`trunk_pcs`) and outer garment layer lockstep (`layers`)
    # from 1-click `rf_skin_plan` while keeping rigid plates free for Stage 2 reassignment.
    layer_mask = np.zeros(len(Vw), dtype=bool)
    loose_mask = np.zeros(len(Vw), dtype=bool)
    trunk_mask = np.zeros(len(Vw), dtype=bool)
    body_mask = np.zeros(len(Vw), dtype=bool)
    if (isinstance(parsed_plan, dict)
            and parsed_plan.get("mesh_key") == mkey
            and int(parsed_plan.get("n_pieces", -1)) == len(np.unique(piece))):
        trunk_pcs = {int(x) for x in parsed_plan.get("trunk_pcs", ())}
        if trunk_pcs:
            trunk_mask = np.isin(piece, list(trunk_pcs))
        layer_pcs_set = {int(x) for x in parsed_plan.get("layers", ())}
        holder_pcs_set = {int(x) for x in parsed_plan.get("holders", ())}
        if layer_pcs_set and (holder_pcs_set - layer_pcs_set):
            lm = np.isin(piece, list(layer_pcs_set)) & non_stiff
            bm = np.isin(piece, list(holder_pcs_set - layer_pcs_set))
            if lm.any() and bm.any():
                layer_mask = lm
                body_mask = bm
    active_mask = non_stiff & ~layer_mask
    W_base_w = W.copy()

    fit_mask = active_mask.copy()
    if active_mask.any():
        pcs_ns, cnts_ns = np.unique(piece[active_mask], return_counts=True)
        biggest_pc = int(pcs_ns[int(np.argmax(cnts_ns))])
        if cnts_ns.max() >= 0.25 * active_mask.sum():
            fit_mask = (piece == biggest_pc) & active_mask

    pelv_i = idx.get("pelvis")
    cx = float(new_h[pelv_i, 0]) if pelv_i is not None else 0.0
    coarse = float(np.linalg.norm(Vw[Tw[:, 0]] - Vw[Tw[:, 1]], axis=1).mean()) > 1.5 * skin.EDGE * H

    # Stage 1: Lockstep C-infinity pullback across moved joints (preserving helper ratios!)
    moved_pairs = []
    moved_band = np.zeros(len(Vw), dtype=bool)
    moved_hips = False
    moved_forearms = set()
    moved_upperarms = set()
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
        is_hip = cname.startswith("thigh.")
        is_shoulder = cname.startswith("upperarm.")
        side_sign = 1 if cname.endswith(".L") else (-1 if cname.endswith(".R") else 0)
        p_cols = [pi]
        c_cols = [ci]
        if is_shoulder:
            s = cname.partition(".")[2]
            for sp in ("spine_03", "spine_02"):
                if sp in idx and idx[sp] not in p_cols:
                    p_cols.append(idx[sp])
            for hp in (f"upperarm_swing.{s}", f"upperarm_twist.{s}"):
                if hp in idx and idx[hp] not in c_cols:
                    c_cols.append(idx[hp])
        elif cname.startswith("forearm."):
            s = cname.partition(".")[2]
            for hp in (f"upperarm_swing.{s}", f"upperarm_twist.{s}"):
                if hp in idx and idx[hp] not in p_cols:
                    p_cols.append(idx[hp])
            ft = idx.get(f"forearm_twist.{s}")
            if ft is not None:
                c_cols.append(ft)
        elif cname.startswith("hand."):
            s = cname.partition(".")[2]
            ft = idx.get(f"forearm_twist.{s}")
            if ft is not None and ft not in p_cols:
                p_cols.append(ft)

        mv_j = float(np.linalg.norm(new_h[ci] - old_h[ci])) / H
        if mv_j >= 0.035:
            moved_pairs.append((pi, ci, mv_j))
        did, band = _pullback_joint(
            W, Vw, fit_mask, active_mask, pi, p_cols, ci, c_cols,
            old_h[pi], old_t[pi], new_h[pi], new_t[pi],
            old_h[ci], old_t[ci], new_h[ci], new_t[ci],
            H, is_hip, is_shoulder, side_sign, cx,
            w_sig_min=0.105 if (layer_mask.any() and not coarse) else 0.070,
        )
        if did:
            if band is not None:
                moved_band |= band
            if is_hip:
                moved_hips = True
            elif cname.startswith("forearm."):
                moved_forearms.add(cname.partition(".")[2])
            elif cname.startswith("upperarm."):
                moved_upperarms.add(cname.partition(".")[2])

    # Stage 2: Reassign small rigid plates when a large joint move (> 3.5% H) shifted their centroid
    if rigid_pieces and moved_pairs:
        adj = {}
        for pi, ci, mv in moved_pairs:
            if mv < 0.035:
                continue
            adj.setdefault(pi, set()).add(ci)
            adj.setdefault(ci, set()).add(pi)
        for pc, (m, owner, ext) in rigid_pieces.items():
            cands = adj.get(owner)
            if not cands:
                continue
            if str(rig.data.bones[names[owner]].get(ROLE, "")).startswith("eye."):
                continue
            ctr = Vw[m].mean(axis=0)
            d_cur = _seg_dist(ctr, new_h[owner], new_t[owner])
            best_j, best_d = owner, d_cur
            for nb in cands:
                if nb == pelv_i:
                    continue
                dn = _seg_dist(ctr, new_h[nb], new_t[nb])
                if dn < best_d:
                    best_d, best_j = dn, nb
            if best_j != owner and best_d < 0.85 * d_cur:
                W[m] = 0.0
                W[m, best_j] = 1.0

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
                W_lay = np.maximum(W_base_w[li] + dW_lay, 0.0)
                rs = W_lay.sum(axis=1, keepdims=True)
                W[li] = np.where(rs > 1e-12, W_lay / np.maximum(rs, 1e-12), W_base_w[li])
        if loose_mask.any():
            worn = body_mask | layer_mask
            wi = np.flatnonzero(worn)
            remap = np.full(len(Vw), -1, dtype=np.int64)
            remap[wi] = np.arange(len(wi))
            Tw_loc = remap[Tw[worn[Tw[:, 0]]]]
            if len(Tw_loc):
                oi = np.flatnonzero(loose_mask)
                dW_worn = W[wi] - W_base_w[wi]
                dW_loose = skin.transfer(Vw[wi], Tw_loc, dW_worn, Vw[oi])
                W_loose = np.maximum(W_base_w[oi] + dW_loose, 0.0)
                rs = W_loose.sum(axis=1, keepdims=True)
                W[oi] = np.where(rs > 1e-12, W_loose / np.maximum(rs, 1e-12), W_base_w[oi])

    # Stage 3: Shared skin.py refinement (hanging-arm moved-band smoothing, crotch, gown, targeted
    # mid-limb bleed cap on moved limbs, hands-off-legs, twists, lockstep layers, and tear easing).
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
        if moved_band.any():
            if coarse and max_move >= 0.032 and not has_hanging_arms:
                skin._relax(W, Tw, moved_band & active_mask, 5, 0.45)
            elif has_hanging_arms or (layer_mask.any() and not coarse):
                skin._relax(W, Tw, moved_band & active_mask, 2, 0.35)
        if moved_hips:
            skin._crotch(W, Vw, Tw, names, H, piece)
            gown = skin._gown_blend(W, Vw, Tw, piece, rig, names, H, stiff | layer_mask)
        else:
            gown = np.zeros(len(Vw), dtype=bool)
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
                    trig, floor_cap = 0.25, 0.08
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
        if moved_forearms:
            skin._twist_ramp(W, Vw, rig, names)
        if moved_upperarms or moved_hips:
            skin._hands_off_legs(W, names, Tw, active_mask)
        if moved_upperarms and not coarse:
            skin._upperarm_twist(W, Vw, rig, names, active_mask, max_influences)
        lining_mask = None
        if moved_band.any() or capped_verts.any():
            if len(Vw) <= 60000:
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
            else:
                # Localized submesh untear around moved joints for dense >60k sculpts
                zone = skin._rings(Tw, (moved_band | capped_verts) & active_mask, 4)
                tz = Tw[zone[Tw].all(1)]
                if len(tz):
                    sub_v = np.unique(tz)
                    if len(sub_v) <= 60000:
                        loc = np.full(len(Vw), -1, dtype=np.int64)
                        loc[sub_v] = np.arange(len(sub_v))
                        Ws = W[sub_v].copy()
                        fit.untear(Vw[sub_v], loc[tz], Ws, rig, names, active_mask[sub_v])
                        W[sub_v] = Ws
        _sync_layers()
        if layer_mask.any() and moved_hips and len(Vw) <= 60000 and "thigh.L" in idx and "thigh.R" in idx:
            hip_z = 0.5 * (new_h[idx["thigh.L"], 2] + new_h[idx["thigh.R"], 2])
            lay_lo = layer_mask & (Vw[:, 2] < hip_z + 0.01 * H)
            if lay_lo.any():
                fit.untear(Vw, Tw, W, rig, names, lay_lo,
                           extra_poses=_repin_extra_poses, ignore_collapse=lining_mask)
        skin._share_twins(W, Vw, piece, 1e-4 * H, names)
    W_pre_clean = W.copy() if (is_humanoid and len(Vw) <= 60000) else None
    W = skin.clean(W, max_influences)
    if is_humanoid and W_pre_clean is not None:
        cut_chg = (np.abs(W - W_pre_clean).sum(1) > 1e-3) & moved_band
        seed = (moved_band | capped_verts | cut_chg) & active_mask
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
                    W = skin.clean(W, max_influences)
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
                    W = skin.clean(W, max_influences)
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
                    W = skin.clean(W, max_influences)

    applied = {}
    for ob, off, count in parts_list:
        W_out = W[inv[off : off + count]]
        skin._write(ob, W_out, names, None, max_influences)
        skin._hook(ob, rig)
        applied[ob.name] = W_out.copy()
    _BASE_CACHE[bkey] = (base_jpos, base_W, applied)
    record_digest(rig, objects, names)
    rig["rf_jpos"] = {b.name: list(b.head_local) + list(b.tail_local) for b in rig.data.bones if b.use_deform}
    return True, [f"repinned weights via lockstep pullback in {time.time() - t0:.1f} s"]
