# Canonical UE capture-driver script sent to ProgrammaticToolset.execute_tool_script.
# The two first lines (OBJ_LABEL / VAR) are replaced per call. Kept here for the
# record; the ML session cannot run this file directly.
OBJ_LABEL = "GoldItem"
VAR = 0

import json, math

def call(tool, args):
    return execute_tool(tool, json.dumps(args))["returnValue"]  # noqa: F821

ST = "editor_toolset.toolsets.scene.SceneTools."
AT = "editor_toolset.toolsets.actor.ActorTools."
OT = "editor_toolset.toolsets.object.ObjectTools."
EA = "EditorToolset.EditorAppToolset."
NO_ANNOT = {"gridSpacing": 0, "gridExtent": 0, "gridHeight": 0,
            "maxLabelDistance": 0, "classFilter": None, "maxLabels": 0}
MASK_MAT = "/Game/GoldAssets/Materials/M_MaskWhite.M_MaskWhite"
GOLD_MAT = "/Game/GoldAssets/Materials/M_Gold.M_Gold"
BOARD_Z = 5.0

# label: (park_loc[at cell, z on floor+spec], rot(P,Y,R), cell)
SPEC = {
  "GoldItem":        ([0.2249, -2.0291, 0.2724], [0, 10, 90], [0, 0]),
  "RingInfinity":    ([-59.511, 59.2919, -0.4708], [0, 35, 90], [-60, 60]),
  "A_16":            ([-0.038, 59.9376, -0.0432], [0, -20, 0], [0, 60]),
  "Model_00":        ([60.4486, 59.5952, 0.1521], [0, 50, 90], [60, 60]),
  "Obj_Mesh":        ([-59.7897, 0.1264, 0.0], [0, -40, 0], [-60, 0]),
  "Ornamental_Ring": ([60.3762, -1.0336, 0.4], [0, 20, 90], [60, 0]),
  "Key_STL":         ([-60.1671, -60.1496, -0.025], [0, -55, 0], [-60, -60]),
  "Upload_4617313":  ([0.5764, -60.9984, 0.3], [0, 30, 90], [0, -60]),
  "Upload_5996235":  ([60.9182, -60.4385, 0.6129], [0, 65, 90], [60, -60]),
}
VIEWS = [(89.9, 0), (45, 0), (45, 90), (45, 180), (45, 270),
         (30, 60), (30, 180), (30, 300),
         (18, 45), (18, 135), (18, 225), (18, 315)]
# per-variant: softbox, fillL, fillR, key intensity, key rot, key color, yaw offset
VARIANTS = {
  0: (50.0, 0.5, 0.5, 5.0, (-50, 160), (255, 255, 255), 0.0),
  1: (12.0, 2.5, 0.15, 8.0, (-35, 250), (255, 200, 150), 25.0),
  2: (4.0, 1.2, 1.2, 1.5, (-65, 60), (205, 220, 255), -40.0),
}

def find(name):
    return call(ST + "find_actors", {"name": name, "tag": "", "collision_channels": []})[0]

def light_comp(name):
    return call(AT + "get_components", {"actor": find(name),
        "component_type": {"refPath": "/Script/Engine.LightComponentBase"}})[0]

def setp(inst, vals):
    call(OT + "set_properties", {"instance": inst, "values": json.dumps(vals)})

def capture(xf):
    call(EA + "CaptureViewport", {"captureTransform": xf, "annotations": NO_ANNOT, "bShowUI": False})
    return call(EA + "CaptureViewport", {"captureTransform": xf, "annotations": NO_ANNOT, "bShowUI": False})

def rigviews(aim, r):
    out = []
    for el, az in VIEWS:
        elr, azr = math.radians(el), math.radians(az)
        c = (aim[0] + r*math.cos(elr)*math.cos(azr),
             aim[1] + r*math.cos(elr)*math.sin(azr),
             aim[2] + r*math.sin(elr))
        dx, dy, dz = aim[0]-c[0], aim[1]-c[1], aim[2]-c[2]
        yaw = math.degrees(math.atan2(dy, dx))
        pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
        out.append(((el, az), {"location": {"x": c[0], "y": c[1], "z": c[2]},
                    "rotation": {"pitch": pitch, "yaw": yaw, "roll": 0}}))
    return out

def run():
    soft, fl, fr, keyI, keyRot, keyCol, yawoff = VARIANTS[VAR]
    gold_actors = call(ST + "get_actors_in_folder", {"folder_path": "GoldObjects", "recursive": True})
    target = None
    for a in gold_actors:
        lbl = call(AT + "get_label", {"actor": a})
        loc, rot, cell = SPEC[lbl]
        if lbl == OBJ_LABEL:
            target = a
            call(AT + "set_actor_transform", {"actor": a, "xform": {
                "location": {"x": loc[0]-cell[0], "y": loc[1]-cell[1], "z": loc[2]+BOARD_Z},
                "rotation": {"pitch": rot[0], "yaw": rot[1]+yawoff, "roll": rot[2]}}, "worldspace": True})
        else:
            call(AT + "set_actor_transform", {"actor": a, "xform": {
                "location": {"x": loc[0], "y": loc[1], "z": loc[2]+2.0},
                "rotation": {"pitch": rot[0], "yaw": rot[1], "roll": rot[2]}}, "worldspace": True})
    # variant lighting
    lights = {n: light_comp(n) for n in ["Softbox_Top", "Fill_FrontL", "Fill_FrontR", "KeyLight", "FillSky"]}
    key_actor = find("KeyLight")
    setp(lights["Softbox_Top"], {"Intensity": soft})
    setp(lights["Fill_FrontL"], {"Intensity": fl})
    setp(lights["Fill_FrontR"], {"Intensity": fr})
    setp(lights["KeyLight"], {"Intensity": keyI,
        "LightColor": {"R": keyCol[0], "G": keyCol[1], "B": keyCol[2], "A": 255}})
    call(AT + "set_actor_transform", {"actor": key_actor, "xform": {
        "rotation": {"pitch": keyRot[0], "yaw": keyRot[1], "roll": 0}}, "worldspace": True})
    # framing from live bounds
    b = call(AT + "get_actor_bounds", {"actor": target})
    aim = ((b["min"]["x"]+b["max"]["x"])/2.0, (b["min"]["y"]+b["max"]["y"])/2.0,
           (b["min"]["z"]+b["max"]["z"])/2.0)
    ext = max(b["max"]["x"]-b["min"]["x"], b["max"]["y"]-b["min"]["y"])
    r = min(13.0, max(6.0, 3.2*ext))
    views = rigviews(aim, r)
    out = {"obj": OBJ_LABEL, "var": VAR, "board_z": BOARD_Z, "aim": list(aim),
           "radius": r, "yaw_offset": yawoff, "lighting": "var%d" % VAR,
           "rgb": [], "mask": []}
    for (el, az), xf in views:
        cap = capture(xf)
        out["rgb"].append({"el": el, "az": az, "fov": cap["cameraFOV"],
            "cameraLocation": cap["cameraLocation"], "cameraRotation": cap["cameraRotation"],
            "png_b64": cap["image"]["data"]})
    # mask pass
    ppv = find("FixedExposure")
    saved = {}
    for n, c in lights.items():
        saved[n] = json.loads(call(OT + "get_properties", {"instance": c, "properties": ["Intensity"]}))["Intensity"]
        setp(c, {"Intensity": 0.0})
    mesh = call(AT + "get_components", {"actor": target,
        "component_type": {"refPath": "/Script/Engine.StaticMeshComponent"}})[0]
    setp(mesh, {"OverrideMaterials": [MASK_MAT]})
    setp(ppv, {"Settings": {"AutoExposureMinBrightness": 0.05, "AutoExposureMaxBrightness": 0.05,
                             "bOverride_BloomIntensity": True, "BloomIntensity": 0.0}})
    for (el, az), xf in views:
        cap = capture(xf)
        out["mask"].append({"el": el, "az": az, "fov": cap["cameraFOV"],
            "cameraLocation": cap["cameraLocation"], "cameraRotation": cap["cameraRotation"],
            "png_b64": cap["image"]["data"]})
    # restore
    setp(mesh, {"OverrideMaterials": [GOLD_MAT]})
    for n, c in lights.items():
        setp(c, {"Intensity": saved[n]})
    setp(ppv, {"Settings": {"AutoExposureMinBrightness": 7.5, "AutoExposureMaxBrightness": 7.5,
                             "bOverride_BloomIntensity": False}})
    return out
