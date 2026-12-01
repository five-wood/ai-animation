-- Dump skeleton composition of a .max file (run via 3dsmaxbatch)
(
	local src = "D:\\Project\\ai-animation\\11101_01(10.22).max"
	local dst = "D:\\Project\\ai-animation\\work\\max_bones.tsv"
	loadMaxFile src useFileUnits:true quiet:true

	-- collect bones used by Skin modifiers
	local skinned = #()
	local skinMeshes = #()
	for o in objects do (
		for m in o.modifiers where classOf m == Skin do (
			append skinMeshes o.name
			-- skinOps needs the modifier panel; read bone list from dependents instead
			for d in refs.dependsOn m where isValidNode d do appendIfUnique skinned d.name
		)
	)

	local f = createFile dst
	format "name\tclass\tsuperclass\tparent\tskinned\thidden\tlayer\n" to:f
	for o in objects do (
		local c = classOf o
		local isGeo = (superClassOf o == GeometryClass) and c != BoneGeometry and c != Biped_Object and c != CATBone and c != HubObject
		local p = if o.parent != undefined then o.parent.name else ""
		format "%\t%\t%\t%\t%\t%\t%\n" o.name c (superClassOf o) p (findItem skinned o.name > 0) o.isHidden o.layer.name to:f
	)
	format "#skinMeshes\t%\n" skinMeshes to:f
	format "#maxVersion\t%\n" (maxVersion()) to:f
	close f
)
