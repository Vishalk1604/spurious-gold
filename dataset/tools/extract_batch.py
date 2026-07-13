"""Extract batched CaptureViewport results (ProgrammaticToolset runs) into PNGs.

The UE session batches N captures per execute_tool_script call; the harness saves
the oversized JSON result to  <session>/tool-results/mcp-unreal-mcp-call_tool-<ts>.txt.
That file contains {"returnValue": "<json-string>"} where the inner JSON has our
script's dict: {"views": [{el, az, cameraLocation, cameraRotation, fov, png_b64}, ...]}.

Usage:
  python extract_batch.py <toolresult.txt> <out_dir> [--prefix view]
Writes <out_dir>/<prefix>_XX.png (raw, native resolution) + <out_dir>/<prefix>_meta.json
with the exact UE camera pose/fov per image. No cropping here - downstream decides.
"""
import sys, os, json, base64, argparse


def load_result(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        outer = json.load(f)
    # outer may be {"returnValue": "<json str>"} or already the dict
    inner = outer["returnValue"] if "returnValue" in outer else outer
    if isinstance(inner, str):
        inner = json.loads(inner)
    return inner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("toolresult")
    ap.add_argument("out_dir")
    ap.add_argument("--prefix", default="view")
    args = ap.parse_args()

    data = load_result(args.toolresult)
    views = data["views"]
    os.makedirs(args.out_dir, exist_ok=True)
    meta = []
    for i, v in enumerate(views):
        png = base64.b64decode(v.pop("png_b64"))
        name = "%s_%02d.png" % (args.prefix, i)
        with open(os.path.join(args.out_dir, name), "wb") as f:
            f.write(png)
        v["image"] = name
        meta.append(v)
        print("%s  el=%s az=%s fov=%s  %d bytes" %
              (name, v.get("el"), v.get("az"), v.get("fov"), len(png)))
    with open(os.path.join(args.out_dir, "%s_meta.json" % args.prefix), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
