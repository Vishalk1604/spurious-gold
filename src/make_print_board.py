"""Generate a print-ready ChArUco sheet with a built-in scale ruler for verification.

The printed square size is THE metric anchor of the whole pipeline, so the sheet carries
a 100 mm calibration bar and labels. Workflow:
  1. print board_print.png at **100% / Actual size** (NOT "fit to page"),
  2. lay a ruler on the printed 100 mm bar,
  3. if it reads exactly 100 mm -> the board is true, square = 20.0 mm (nothing to do),
     if it reads X mm       -> set BoardSpec.square_length_mm = 20 * X / 100 in src/charuco.py.

Run:  python -m src.make_print_board            # -> board_print.png (600 dpi)
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.charuco import BoardSpec, make_board

DPI = 600
PXMM = DPI / 25.4


def _font(px):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, int(px))
        except Exception:
            continue
    return ImageFont.load_default()


def main(out="board_print.png"):
    spec = BoardSpec()
    bw_mm, bh_mm = spec.squares_x * spec.square_length_mm, spec.squares_y * spec.square_length_mm
    board_px = (int(round(bw_mm * PXMM)), int(round(bh_mm * PXMM)))
    board = Image.fromarray(make_board(spec).generateImage(board_px)).convert("L")

    marg = int(12 * PXMM)                       # 12 mm white margin (quiet zone)
    cap = int(46 * PXMM)                        # caption/ruler strip height
    W = board.width + 2 * marg
    H = board.height + 2 * marg + cap
    sheet = Image.new("L", (W, H), 255)
    sheet.paste(board, (marg, marg))
    d = ImageDraw.Draw(sheet)

    # crop/edge corner ticks at the exact 140x100 board rectangle (for measuring the board)
    x0, y0, x1, y1 = marg, marg, marg + board.width, marg + board.height
    t = int(3 * PXMM)
    for (cx, cy, dx, dy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        d.line([(cx, cy), (cx + dx * t, cy)], fill=0, width=int(0.4 * PXMM))
        d.line([(cx, cy), (cx, cy + dy * t)], fill=0, width=int(0.4 * PXMM))

    # 100 mm calibration bar in the caption strip
    by = y1 + int(12 * PXMM)
    bx0 = marg
    bx1 = marg + int(round(100 * PXMM))
    d.line([(bx0, by), (bx1, by)], fill=0, width=int(0.6 * PXMM))
    for mm in range(0, 101, 10):                # tick every 10 mm, taller at 0/50/100
        x = marg + int(round(mm * PXMM))
        h = int((5 if mm % 50 == 0 else 3) * PXMM)
        d.line([(x, by), (x, by - h)], fill=0, width=int(0.4 * PXMM))
    f = _font(4.2 * PXMM)
    fs = _font(3.0 * PXMM)
    d.text((bx0, by + int(1.5 * PXMM)), "0", font=fs, fill=0)
    d.text((marg + int(50 * PXMM), by + int(1.5 * PXMM)), "50", font=fs, fill=0)
    d.text((bx1 - int(6 * PXMM), by + int(1.5 * PXMM)), "100 mm", font=fs, fill=0)
    d.text((marg, y1 + int(1.5 * PXMM)),
           "Lumina ChArUco  ·  7x5  ·  DICT_4X4_50  ·  1 square = 20.0 mm", font=f, fill=0)
    d.text((marg, by + int(7 * PXMM)),
           "Print at 100% / Actual size, then measure this 100 mm bar.", font=fs, fill=0)
    d.text((marg, by + int(11 * PXMM)),
           "If it reads X mm, set square_length_mm = 20 * X / 100 in src/charuco.py.",
           font=fs, fill=0)

    sheet.save(out, dpi=(DPI, DPI))
    print(f"Wrote {out}  ({W}x{H}px @ {DPI}dpi = {W/PXMM:.0f}x{H/PXMM:.0f} mm).")
    print("Print at 100%/Actual size. Measure the 100 mm bar: if it reads X mm, set "
          "BoardSpec.square_length_mm = 20 * X/100 in src/charuco.py.")


if __name__ == "__main__":
    main()
