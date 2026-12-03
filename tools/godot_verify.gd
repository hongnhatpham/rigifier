extends SceneTree

# Real headless Godot 4 GLB verification script used by tools/product_bench.py (Suite G).
# Imports an exported .glb via GLTFDocument, attaches the scene to the live SceneTree,
# inspects Skeleton3D, Godot's built-in SkeletonProfileHumanoid match, skinned mesh counts,
# local & world-space skeleton height/scale, and plays back the AnimationPlayer clip at
# t=0, 0.25, 0.5, 0.75, 1.0 to prove bones genuinely animate inside Godot 4.

var _root: Node = null
var _stage := 0

func _process(_delta: float) -> bool:
	if _stage == 0:
		_stage = 1
		var args = OS.get_cmdline_user_args()
		if args.size() < 1:
			print("GODOT_ERR: missing glb path")
			quit(1)
			return true
		var path = args[0]
		var doc = GLTFDocument.new()
		var state = GLTFState.new()
		# Discard embedded raster images in headless CLI mode so no display/GPU context is required.
		state.handle_binary_image = GLTFState.HANDLE_BINARY_DISCARD_TEXTURES
		var err = doc.append_from_file(path, state)
		if err != OK:
			print("GODOT_ERR: append_from_file failed code=%d path=%s" % [err, path])
			quit(2)
			return true
		_root = doc.generate_scene(state)
		if _root == null:
			print("GODOT_ERR: generate_scene returned null")
			quit(3)
			return true
		get_root().add_child(_root)
		return false

	# Stage 1: _root is now live inside the SceneTree with full transforms & AnimationPlayer ready!
	var skeletons = []
	var meshes = []
	var players = []
	_walk(_root, skeletons, meshes, players)

	var skel_bones = 0
	var bone_names = []
	var skel_local_h := 0.0
	var skel_world_h := 0.0
	var skel_scale := [1.0, 1.0, 1.0]
	var sk: Skeleton3D = null
	if skeletons.size() > 0:
		sk = skeletons[0]
		skel_bones = sk.get_bone_count()
		sk.force_update_all_bone_transforms()
		var sc = sk.global_transform.basis.get_scale()
		skel_scale = [snappedf(sc.x, 0.001), snappedf(sc.y, 0.001), snappedf(sc.z, 0.001)]
		var lmin_y := 1e9
		var lmax_y := -1e9
		var wmin_y := 1e9
		var wmax_y := -1e9
		for i in range(skel_bones):
			bone_names.append(sk.get_bone_name(i))
			var lp = sk.get_bone_global_pose(i).origin
			var wp = sk.global_transform * lp
			lmin_y = minf(lmin_y, lp.y)
			lmax_y = maxf(lmax_y, lp.y)
			wmin_y = minf(wmin_y, wp.y)
			wmax_y = maxf(wmax_y, wp.y)
		if skel_bones > 0:
			skel_local_h = snappedf(lmax_y - lmin_y, 0.001)
			skel_world_h = snappedf(wmax_y - wmin_y, 0.001)

	var anims = []
	var track_counts = {}
	var max_bone_move_m := 0.0
	var moving_bones := 0
	var anim_played := false
	for ap in players:
		for aname in ap.get_animation_list():
			var anim: Animation = ap.get_animation(aname)
			anims.append(aname)
			track_counts[aname] = anim.get_track_count()
			if not anim_played and sk != null and anim.length > 0.0:
				anim_played = true
				ap.play(aname)
				ap.seek(0.0, true, true)
				ap.advance(0.0)
				sk.force_update_all_bone_transforms()
				var pos0 = []
				for i in range(skel_bones):
					pos0.append(sk.global_transform * sk.get_bone_global_pose(i).origin)
				var bone_max = []
				for i in range(skel_bones):
					bone_max.append(0.0)
				for frac in [0.25, 0.5, 0.75, 1.0]:
					ap.seek(anim.length * frac, true, true)
					ap.advance(0.0)
					sk.force_update_all_bone_transforms()
					for i in range(skel_bones):
						var pw = sk.global_transform * sk.get_bone_global_pose(i).origin
						var d = pw.distance_to(pos0[i])
						if d > bone_max[i]:
							bone_max[i] = d
						if d > max_bone_move_m:
							max_bone_move_m = d
				for i in range(skel_bones):
					if bone_max[i] > 0.005:
						moving_bones += 1
				ap.stop()

	var skinned_meshes := 0
	var mesh_names = []
	var aabb := AABB()
	var has_aabb := false
	for mi in meshes:
		mesh_names.append(mi.name)
		if mi.get("skin") != null:
			skinned_meshes += 1
		var ma: AABB
		if mi is MeshInstance3D and mi.mesh != null:
			ma = mi.mesh.get_aabb()
		elif mi is ImporterMeshInstance3D and mi.mesh != null:
			var arr_mesh = mi.mesh.get_mesh()
			if arr_mesh != null:
				ma = arr_mesh.get_aabb()
		if ma.size.length() > 0.0:
			if not has_aabb:
				aabb = ma
				has_aabb = true
			else:
				aabb = aabb.merge(ma)

	var prof = SkeletonProfileHumanoid.new()
	var humanoid_matched := 0
	var bone_set = {}
	for bn in bone_names:
		bone_set[bn] = true
	for i in range(prof.bone_size):
		if bone_set.has(prof.get_bone_name(i)):
			humanoid_matched += 1

	var out = {
		"ok": skeletons.size() > 0 and skinned_meshes > 0 and anims.size() > 0 and anim_played and max_bone_move_m > 0.01 and moving_bones >= 1,
		"godot_version": Engine.get_version_info()["string"],
		"skeletons": skeletons.size(),
		"bones": skel_bones,
		"humanoid_profile_matched": humanoid_matched,
		"humanoid_profile_total": prof.bone_size,
		"skeleton_local_height_m": skel_local_h,
		"skeleton_world_height_m": skel_world_h,
		"skeleton_scale": skel_scale,
		"meshes": meshes.size(),
		"skinned_meshes": skinned_meshes,
		"mesh_names": mesh_names,
		"animations": anims,
		"track_counts": track_counts,
		"anim_playback_verified": anim_played,
		"max_bone_displacement_m": snappedf(max_bone_move_m, 0.001),
		"moving_bones": moving_bones,
		"aabb_size_m": [snappedf(aabb.size.x, 0.001), snappedf(aabb.size.y, 0.001), snappedf(aabb.size.z, 0.001)],
	}
	print("GODOT_JSON:" + JSON.stringify(out))
	_root.queue_free()
	quit(0)
	return true

func _walk(n: Node, skeletons: Array, meshes: Array, players: Array):
	if n is Skeleton3D:
		skeletons.append(n)
	elif n is MeshInstance3D or n is ImporterMeshInstance3D:
		meshes.append(n)
	elif n is AnimationPlayer:
		players.append(n)
	for c in n.get_children():
		_walk(c, skeletons, meshes, players)
