extends SceneTree

# Real headless Godot 4 GLB verification script used by tools/product_bench.py (Suite G).
# Imports an exported .glb via GLTFDocument, inspects Skeleton3D, Godot's built-in
# SkeletonProfileHumanoid bone match, skinned ImporterMeshInstance3D/MeshInstance3D counts,
# AnimationPlayer clips & track counts, and world-space AABB height in metres.

func _init():
	var args = OS.get_cmdline_user_args()
	if args.size() < 1:
		print("GODOT_ERR: missing glb path")
		quit(1)
		return
	var path = args[0]
	var doc = GLTFDocument.new()
	var state = GLTFState.new()
	# Discard embedded raster images in headless CLI mode so no display/GPU context is required.
	state.handle_binary_image = GLTFState.HANDLE_BINARY_DISCARD_TEXTURES
	var err = doc.append_from_file(path, state)
	if err != OK:
		print("GODOT_ERR: append_from_file failed code=%d path=%s" % [err, path])
		quit(2)
		return
	var root = doc.generate_scene(state)
	if root == null:
		print("GODOT_ERR: generate_scene returned null")
		quit(3)
		return
	var skeletons = []
	var meshes = []
	var players = []
	_walk(root, skeletons, meshes, players)
	var skel_bones = 0
	var bone_names = []
	var skel_h := 0.0
	if skeletons.size() > 0:
		var sk: Skeleton3D = skeletons[0]
		skel_bones = sk.get_bone_count()
		var min_y := 1e9
		var max_y := -1e9
		for i in range(skel_bones):
			bone_names.append(sk.get_bone_name(i))
			var p = sk.get_bone_global_pose(i).origin
			min_y = minf(min_y, p.y)
			max_y = maxf(max_y, p.y)
		if skel_bones > 0:
			skel_h = snappedf(max_y - min_y, 0.001)
	var anims = []
	var track_counts = {}
	for ap in players:
		for aname in ap.get_animation_list():
			var anim: Animation = ap.get_animation(aname)
			anims.append(aname)
			track_counts[aname] = anim.get_track_count()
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
		"ok": skeletons.size() > 0 and skinned_meshes > 0 and anims.size() > 0,
		"godot_version": Engine.get_version_info()["string"],
		"skeletons": skeletons.size(),
		"bones": skel_bones,
		"humanoid_profile_matched": humanoid_matched,
		"humanoid_profile_total": prof.bone_size,
		"skeleton_height_m": skel_h,
		"meshes": meshes.size(),
		"skinned_meshes": skinned_meshes,
		"mesh_names": mesh_names,
		"animations": anims,
		"track_counts": track_counts,
		"aabb_size_m": [snappedf(aabb.size.x, 0.001), snappedf(aabb.size.y, 0.001), snappedf(aabb.size.z, 0.001)],
	}
	print("GODOT_JSON:" + JSON.stringify(out))
	root.free()
	quit(0)

func _walk(n: Node, skeletons: Array, meshes: Array, players: Array):
	if n is Skeleton3D:
		skeletons.append(n)
	elif n is MeshInstance3D or n is ImporterMeshInstance3D:
		meshes.append(n)
	elif n is AnimationPlayer:
		players.append(n)
	for c in n.get_children():
		_walk(c, skeletons, meshes, players)
