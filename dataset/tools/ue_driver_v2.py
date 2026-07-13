# Canonical v2 capture driver — FULL body (reconstructed 2026-07-04, validated
# against GoldItem/var0).
# ✅ 2026-07-04 STATUS: RGB path (PART A/B) + MASK path (PART M) both WORKING at
#   FOV 50 on the maximized 1912x862 viewport. MASK METHOD (solved): the object
#   wears the UNLIT green M_MaskWhite material (emissive 0,20,0) under NORMAL
#   lighting, on the board at its exact RGB position; process_captures green-keys
#   it. No lift, no lights-off, no exposure change (the old emissive-on-black pass
#   failed: lights-off made eye-adaptation crush the scene to black and runtime
#   PPV exposure edits are no-ops on this viewport). Sent to ProgrammaticToolset.execute_tool_script with
# JOB and PART edited per call. v2 vs v1: poses are read LIVE from the 12
# CameraActors in the RigCameras folder (user-adjustable; fixed rig for every
# object) instead of computed from a radius; the mask pass lifts the object AND
# each camera capture transform by +LIFT cm so the emissive mask object hangs in
# empty air (identical relative geometry => RGB extrinsics stay valid).
#
# Split into 3 calls to stay under the per-call session-expiry / payload ceiling:
#   PART "A" -> full scene setup + RGB for rig cams 0-5 (+ job meta: aim/board_z/lift/lighting)
#   PART "B" -> RGB for rig cams 6-11 (scene already staged by A)
#   PART "M" -> 12 mask views (object + cameras lifted +LIFT), then restore
# Process the three saved tool-result files with:
#   python dataset/tools/process_captures.py --split <A.txt> <B.txt> <M.txt>
JOB = ("GoldItem", 0)
PART = "A"          # "A" | "B" | "M"
LIFT = 50.0
BZ = 5.0
# CaptureViewport uses the EDITOR VIEWPORT's FOV (there is no per-capture FOV arg
# and no MCP tool to set it). v2 reference GoldItem/var0 was shot at FOV 50. The
# driver hard-aborts if the live viewport FOV != TARGET_FOV so a wrong-FOV session
# can never contaminate the dataset. To proceed: set the editor perspective
# viewport FOV to 50 (viewport ▾ menu → Field of View → 50), then re-run.
TARGET_FOV = 50.0
FOV_TOL = 0.6

import json, time

def call(t, a):
    return execute_tool(t, json.dumps(a))["returnValue"]  # noqa: F821

ST = "editor_toolset.toolsets.scene.SceneTools."
AT = "editor_toolset.toolsets.actor.ActorTools."
OT = "editor_toolset.toolsets.object.ObjectTools."
EA = "EditorToolset.EditorAppToolset."
NA = {"gridSpacing": 0, "gridExtent": 0, "gridHeight": 0,
      "maxLabelDistance": 0, "classFilter": None, "maxLabels": 0}
MM = "/Game/GoldAssets/Materials/M_MaskWhite.M_MaskWhite"
GM = "/Game/GoldAssets/Materials/M_Gold.M_Gold"
SPEC = {  # label: (rest loc, rot(P,Y,R), park cell)
    "GoldItem": ([0.2249, -2.0291, 0.2724], [0, 10, 90], [0, 0]),
    "RingInfinity": ([-59.511, 59.2919, -0.4708], [0, 35, 90], [-60, 60]),
    "A_16": ([-0.038, 59.9376, -0.0432], [0, -20, 0], [0, 60]),
    "Model_00": ([60.4486, 59.5952, 0.1521], [0, 50, 90], [60, 60]),
    "Obj_Mesh": ([-59.7897, 0.1264, 0.0], [0, -40, 0], [-60, 0]),
    "Ornamental_Ring": ([60.3762, -1.0336, 0.4], [0, 20, 90], [60, 0]),
    "Key_STL": ([-60.1671, -60.1496, -0.025], [0, -55, 0], [-60, -60]),
    "Upload_4617313": ([0.5764, -60.9984, 0.3], [0, 30, 90], [0, -60]),
    "Upload_5996235": ([60.9182, -60.4385, 0.6129], [0, 65, 90], [60, -60]),
}
# per-variant: softbox, fillL, fillR, key intensity, key rot(P,Y), key color, yaw offset
# VERSION A (chosen 2026-07-05): even/soft open-table light — SAME lighting all variants,
# variants differ only by object YAW for pose diversity. FillSky(skylight)=4 set in place_scene.
VAR = {0: (20.0, 1.0, 1.0, 1.0, (-55, 160), (255, 255, 255), 0.0),
       1: (20.0, 1.0, 1.0, 1.0, (-55, 160), (255, 255, 255), 25.0),
       2: (20.0, 1.0, 1.0, 1.0, (-55, 160), (255, 255, 255), -40.0)}


def find(n):
    return call(ST + "find_actors", {"name": n, "tag": "", "collision_channels": []})[0]

def lightc(n):
    return call(AT + "get_components", {"actor": find(n),
        "component_type": {"refPath": "/Script/Engine.LightComponentBase"}})[0]

def setp(inst, vals):
    call(OT + "set_properties", {"instance": inst, "values": json.dumps(vals)})

def getT(actor):
    return call(AT + "get_actor_transform", {"actor": actor})

def cap(xf, settle):
    # double-capture: first frame after a viewport teleport has no TSR history
    call(EA + "CaptureViewport", {"captureTransform": xf, "annotations": NA, "bShowUI": False})
    time.sleep(settle)
    return call(EA + "CaptureViewport", {"captureTransform": xf, "annotations": NA, "bShowUI": False})

def rig_transforms():
    acts = call(ST + "get_actors_in_folder", {"folder_path": "RigCameras", "recursive": True})
    pairs = sorted(((call(AT + "get_label", {"actor": a}), a) for a in acts), key=lambda p: p[0])
    out = []
    for lbl, a in pairs:
        xf = getT(a)
        out.append((lbl, xf["location"], xf["rotation"]))
    return out

def object_map():
    gold = call(ST + "get_actors_in_folder", {"folder_path": "GoldObjects", "recursive": True})
    return {call(AT + "get_label", {"actor": a}): a for a in gold}

def place_scene(obj, var):
    soft, fl, fr, keyI, keyRot, keyCol, yawoff = VAR[var]
    m = object_map()
    for lbl, a in m.items():
        loc, rot, cell = SPEC[lbl]
        if lbl == obj:
            call(AT + "set_actor_transform", {"actor": a, "xform": {
                "location": {"x": loc[0] - cell[0], "y": loc[1] - cell[1], "z": loc[2] + BZ},
                "rotation": {"pitch": rot[0], "yaw": rot[1] + yawoff, "roll": rot[2]}}, "worldspace": True})
        else:
            # non-target objects: move OUT OF VIEW (new open-table scene, 2026-07-05).
            # No walls, no parked clutter -> clean even-lit object on the Foundation table.
            call(AT + "set_actor_transform", {"actor": a, "xform": {
                "location": {"x": loc[0], "y": loc[1], "z": -10000.0},
                "rotation": {"pitch": rot[0], "yaw": rot[1], "roll": rot[2]}}, "worldspace": True})
    lights = {n: lightc(n) for n in ["Softbox_Top", "Fill_FrontL", "Fill_FrontR", "KeyLight", "FillSky"]}
    setp(lights["Softbox_Top"], {"Intensity": soft})
    setp(lights["Fill_FrontL"], {"Intensity": fl})
    setp(lights["Fill_FrontR"], {"Intensity": fr})
    setp(lights["FillSky"], {"Intensity": 4.0})     # version A even skylight
    setp(lights["KeyLight"], {"Intensity": keyI,
        "LightColor": {"R": keyCol[0], "G": keyCol[1], "B": keyCol[2], "A": 255}})
    call(AT + "set_actor_transform", {"actor": find("KeyLight"), "xform": {
        "rotation": {"pitch": keyRot[0], "yaw": keyRot[1], "roll": 0}}, "worldspace": True})
    return m[obj], lights, yawoff

def aim_of(target):
    b = call(AT + "get_actor_bounds", {"actor": target})
    return [(b["min"]["x"] + b["max"]["x"]) / 2.0,
            (b["min"]["y"] + b["max"]["y"]) / 2.0,
            (b["min"]["z"] + b["max"]["z"]) / 2.0]

def shoot(cams, idxs, settle, dz=0.0):
    out = []
    for i in idxs:
        lbl, loc, rot = cams[i]
        xf = {"location": {"x": loc["x"], "y": loc["y"], "z": loc["z"] + dz}, "rotation": rot}
        c = cap(xf, settle)
        out.append({"cam": lbl, "el": None, "az": None, "fov": c["cameraFOV"],
                    "cameraLocation": c["cameraLocation"], "cameraRotation": c["cameraRotation"],
                    "png_b64": c["image"]["data"]})
    return out


def check_fov(cams):
    # single probe capture; refuse to proceed unless the viewport FOV matches
    lbl, loc, rot = cams[0]
    c = call(EA + "CaptureViewport", {"captureTransform": {"location": loc, "rotation": rot},
        "annotations": NA, "bShowUI": False})
    fov = c["cameraFOV"]
    if abs(fov - TARGET_FOV) > FOV_TOL:
        return fov
    return None


def run():
    obj, var = JOB
    if PART in ("A", "B"):
        target, lights, yawoff = place_scene(obj, var)
        cams = rig_transforms()
        bad = check_fov(cams)
        if bad is not None:
            return {"error": "viewport FOV %.1f != TARGET_FOV %.1f; set the editor "
                    "viewport FOV to %.0f before capturing" % (bad, TARGET_FOV, TARGET_FOV),
                    "obj": obj, "var": var, "part": PART}
        idxs = list(range(0, 6)) if PART == "A" else list(range(6, 12))
        rgb = shoot(cams, idxs, 2.5)
        res = {"obj": obj, "var": var, "part": PART, "rgb": rgb}
        if PART == "A":
            res.update({"board_z": BZ, "lift": LIFT, "aim": aim_of(target),
                        "radius": None, "lighting": "var%d" % var, "yaw_offset": yawoff})
        return res

    # PART == "M": GREEN chroma-key mask pass (SOLVED method). Object stays ON the
    # board at its exact RGB position (mask cam == rgb cam => pixel-aligned masks,
    # RGB K/R/t stay valid). It wears the UNLIT green M_MaskWhite (emissive 0,20,0)
    # under NORMAL lighting; process_captures green-keys it (board=b/w, sky=blue,
    # walls=gray carry no saturated green). Lights stay ON so auto-exposure stays
    # sane and the green renders SATURATED inside the shadowed box (lifting the
    # object into bright air/sky instead washed the green out; lights-off crushed
    # everything to black; runtime PPV exposure edits are no-ops on this viewport).
    # KNOWN: at box centre the softbox fixture (~az90) and a wall (~az315) occlude
    # ~2 of the 12 views -> those masks come out empty. This is EXPECTED; carve with
    # allow_miss=2 (see src/carving/validate_ue.py) so the 10 good views define the
    # hull. Validated GoldItem/var0: hull/true ratio 1.074, in the 1.06-2.06 band.
    target, lights, yawoff = place_scene(obj, var)   # identical staging to PART A
    cams = rig_transforms()
    bad = check_fov(cams)
    if bad is not None:
        return {"error": "viewport FOV %.1f != TARGET_FOV %.1f; set the editor "
                "viewport FOV to %.0f before capturing" % (bad, TARGET_FOV, TARGET_FOV),
                "obj": obj, "var": var, "part": "M"}
    mesh = call(AT + "get_components", {"actor": target,
        "component_type": {"refPath": "/Script/Engine.StaticMeshComponent"}})[0]
    setp(mesh, {"OverrideMaterials": [MM]})
    mask = shoot(cams, list(range(12)), 0.6, dz=0.0)
    setp(mesh, {"OverrideMaterials": [GM]})     # restore gold
    return {"obj": obj, "var": var, "part": "M", "mask": mask}
