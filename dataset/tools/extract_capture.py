"""Extract a CaptureViewport MCP tool-result file -> PNG on disk + camera metadata.

The MCP CaptureViewport result is large (base64 image) and gets auto-saved by the
harness to a tool-results .txt file. This script parses that file WITHOUT printing
the base64, decodes the PNG to disk, and prints only the small metadata
(resolution, FOV, camera location/rotation) as JSON.

Usage:
    python extract_capture.py <tool_result_txt> <out_png>
"""
import sys, json, base64, io, re

def load_result(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    # The file may be raw JSON, or JSON embedded in an MCP envelope / prefixed text.
    # Find the first '{' and try json.loads on progressively; fall back to regex.
    start = txt.find("{")
    if start != -1:
        try:
            return json.loads(txt[start:])
        except Exception:
            pass
    return None

def find_field(obj, key):
    """Recursively find first value for key in nested dict/list."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find_field(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_field(v, key)
            if r is not None:
                return r
    return None

def main():
    src, out_png = sys.argv[1], sys.argv[2]
    obj = load_result(src)
    if obj is None:
        # Regex fallback: pull base64 data and scalar fields directly from text.
        with open(src, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read()
        m = re.search(r'"data"\s*:\s*"([A-Za-z0-9+/=]+)"', txt)
        data_b64 = m.group(1) if m else None
        meta = {}
        for k in ("cameraFOV",):
            mm = re.search(r'"%s"\s*:\s*([-0-9.eE]+)' % k, txt)
            if mm: meta[k] = float(mm.group(1))
        loc = None
    else:
        img = find_field(obj, "image") or {}
        data_b64 = img.get("data") if isinstance(img, dict) else None
        meta = {
            "cameraFOV": find_field(obj, "cameraFOV"),
            "cameraLocation": find_field(obj, "cameraLocation"),
            "cameraRotation": find_field(obj, "cameraRotation"),
        }
    if not data_b64:
        print(json.dumps({"error": "no image data found"}))
        return
    raw = base64.b64decode(data_b64)
    with open(out_png, "wb") as f:
        f.write(raw)
    # Read PNG dimensions from the IHDR chunk (no PIL dependency needed).
    w = h = None
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        # IHDR width/height are big-endian uint32 at offset 16 and 20
        import struct
        w, h = struct.unpack(">II", raw[16:24])
    meta["png"] = out_png
    meta["width"] = w
    meta["height"] = h
    meta["bytes"] = len(raw)
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
