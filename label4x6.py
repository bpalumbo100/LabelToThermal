#!/usr/bin/env python3
"""
label4x6 - find the shipping label on a letter-size (8.5x11) page, crop it,
and save it as a 4x6 PDF ready for a thermal label printer.

  python label4x6.py label.pdf                 -> label_4x6.pdf next to the input
  python label4x6.py a.pdf b.pdf -o today.pdf  -> both combined into one file
  python label4x6.py scan.png                  -> scanned / photographed pages work too
  python label4x6.py                           -> no arguments opens a file picker

How it works
  1. Each page is rendered to a grayscale bitmap (used only for detection).
  2. Candidate regions come from four places: ruled rectangles (labels with an
     outer border), where the PDF places an embedded label image, label-sized
     windows slid around each large barcode until their edges sit in white
     space (borderless UPS/FedEx/USPS labels), and blobs of content grouped at
     several spacing scales. Dashed "cut/fold here" lines and the words printed
     on them are ignored.
  3. Candidates are scored on: 2:3 shape, 4x6-ish size, containing a
     carrier-size barcode that runs across the short side, and white space
     around them (a whole thing, not a slice of something bigger).
  4. The winner is cut out of the ORIGINAL PDF as vectors (barcodes stay razor
     sharp), turned upright (PDF text direction, else the embedded image's
     orientation, else "the big barcode goes in the lower half"), and fitted
     onto a 4x6 page. 2-up sheets give two 4x6 pages; pages without a label
     (packing slips, instructions) are skipped.

Print the result at 100% / "Actual size" on 4x6 label stock.

Requires: pip install pymupdf opencv-python-headless numpy
"""

import argparse
import math
import os
import subprocess
import sys

import numpy as np

try:
    import cv2
    try:
        import pymupdf
    except ImportError:  # PyMuPDF older than 1.24.3
        import fitz as pymupdf
except ImportError as e:  # pragma: no cover
    sys.exit(f"Missing dependency ({e.name}). Install with:\n"
             f"  pip install pymupdf opencv-python-headless numpy")

DET_DPI = 150                 # detection resolution (bitmap only; output stays vector)
LABEL_RATIO = 1.5             # 6 / 4
LABEL_AREA = 24.0             # square inches of a 4x6 label
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
_KEEP_OPEN = []


# --------------------------------------------------------------------------- #
# Bitmap helpers
# --------------------------------------------------------------------------- #

def ink_mask(gray):
    """Binary mask (uint8 0/1) of dark pixels; copes with clean renders and grey scans."""
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper = float(np.percentile(gray, 90))
    thr = min(200.0, (otsu + paper) / 2.0)
    return (gray < thr).astype(np.uint8)


def remove_guide_lines(ink, dpi):
    """Drop dashed/dotted cut & fold lines, and thin solid lines spanning most of the page."""
    out = ink.copy()
    H, W = ink.shape
    removed = []
    bridge = max(3, int(0.12 * dpi))
    min_len = int(1.5 * dpi)
    max_thick = max(2, int(0.035 * dpi))
    for horizontal in (True, False):
        kb = (bridge, 1) if horizontal else (1, bridge)
        kl = (min_len, 1) if horizontal else (1, min_len)
        bridged = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, kb))
        segs = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kl))
        n, lab, st, _ = cv2.connectedComponentsWithStats(segs, connectivity=8)
        for i in range(1, n):
            x, y, w, h, _a = st[i]
            length, thick = (w, h) if horizontal else (h, w)
            if thick > max_thick:
                continue
            band = ink[y:y + h, x:x + w]
            along = band.any(axis=0 if horizontal else 1)
            coverage = along.mean()
            page_dim = W if horizontal else H
            if coverage < 0.75 or length > 0.6 * page_dim:
                pad = 1
                ys, xs = max(0, y - pad), max(0, x - pad)
                out[ys:y + h + pad, xs:x + w + pad][
                    bridged[ys:y + h + pad, xs:x + w + pad] > 0] = 0
                removed.append((horizontal, x, y, x + w, y + h))
    # words printed on the guide line itself ("FOLD HERE", "CUT ALONG THIS LINE", scissors)
    if removed:
        n, lab, st, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        band, reach = int(0.12 * dpi), int(1.0 * dpi)
        for (hz, x0, y0, x1, y1) in removed:
            if hz:
                yc = (y0 + y1) // 2
                zx0, zy0, zx1, zy1 = x0 - reach, yc - band, x1 + reach, yc + band
            else:
                xc = (x0 + x1) // 2
                zx0, zy0, zx1, zy1 = xc - band, y0 - reach, xc + band, y1 + reach
            inside = ((st[:, 0] >= zx0) & (st[:, 1] >= zy0) &
                      (st[:, 0] + st[:, 2] <= zx1) & (st[:, 1] + st[:, 3] <= zy1))
            inside[0] = False
            for i in np.nonzero(inside)[0]:
                x, y, w, h, _a = st[i]
                out[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i] = 0
    return out


def barcode_regions(ink, dpi):
    """Find barcode-like areas: dense ink with lots of edges (1D bars, QR, DataMatrix, PDF417, MaxiCode)."""
    f = ink.astype(np.float32)
    win = max(5, int(0.2 * dpi))
    dens = cv2.blur(f, (win, win))
    th = np.zeros_like(f); th[:, 1:] = np.abs(f[:, 1:] - f[:, :-1])
    tv = np.zeros_like(f); tv[1:, :] = np.abs(f[1:, :] - f[:-1, :])
    eh = cv2.blur(th, (win, win))
    ev = cv2.blur(tv, (win, win))
    edges = eh + ev
    mask = (dens > 0.27) & (dens < 0.85) & (edges > 0.13)
    mask = mask.astype(np.uint8)
    k = max(3, int(0.06 * dpi))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    k = max(3, int(0.12 * dpi))  # re-join a barcode split by one wide space
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    min_side = 0.2 * dpi
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if w < min_side or h < min_side:
            continue
        regions.append((x, y, x + w, y + h, a / dpi / dpi))  # area in sq in
    return regions


class Cand:
    __slots__ = ("x0", "y0", "x1", "y1", "kind", "score", "bc", "bc_box", "detail", "rot")

    def __init__(self, x0, y0, x1, y1, kind, rot=None):
        self.x0, self.y0, self.x1, self.y1, self.kind = int(x0), int(y0), int(x1), int(y1), kind
        self.score, self.bc, self.bc_box, self.detail, self.rot = 0.0, 0.0, None, "", rot

    @property
    def area(self):
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)

    def inter(self, o):
        w = min(self.x1, o.x1) - max(self.x0, o.x0)
        h = min(self.y1, o.y1) - max(self.y0, o.y0)
        return max(0, w) * max(0, h)

    def iou(self, o):
        i = self.inter(o)
        return i / float(self.area + o.area - i + 1e-9)


def rect_candidates(ink, dpi):
    """Closed ruled rectangles (label borders)."""
    H, W = ink.shape
    m = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 2.0 * dpi or (w > 0.97 * W and h > 0.97 * H):
            continue
        if cv2.contourArea(c) / float(w * h) < 0.9:
            continue
        if ink[y:y + h, x:x + w].mean() > 0.6:  # a solid black block, not a frame
            continue
        out.append(Cand(x, y, x + w, y + h, "rect"))
    return out


def blob_candidates(clean, dpi):
    """Groups of content merged at several spacing scales."""
    H, W = clean.shape
    out = []
    for s in (0.08, 0.15, 0.25, 0.4):
        k = max(3, int(s * dpi)) | 1
        closed = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        for i in range(1, n):
            x, y, w, h, _a = st[i]
            if min(w, h) < 1.5 * dpi or w * h > 0.9 * W * H:
                continue
            out.append(Cand(x, y, x + w, y + h, "blob"))
    return out


def long_rules(clean, dpi):
    """Solid straight rules/bars at least 2.5in long (labels use them across their full width)."""
    min_len = int(2.5 * dpi)
    out = []
    for horizontal in (True, False):
        kern = (min_len, 1) if horizontal else (1, min_len)
        op = cv2.morphologyEx(clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kern))
        n, lab, st, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
        for i in range(1, n):
            x, y, w, h, _a = st[i]
            if (h if horizontal else w) <= 0.6 * dpi:
                out.append((horizontal, x, y, x + w, y + h))
    return out


def rule_group(rules, horizontal, cx, cy, short_px, long_px, dpi):
    """Rules that run across a label column through (cx, cy) and line up with each other:
    the label must contain all of them. Returns their union box or None."""
    tol = 0.12 * dpi
    mine = []
    for (hz, x0, y0, x1, y1) in rules:
        if hz != horizontal:
            continue
        a0, a1, pos = (x0, x1, (y0 + y1) / 2) if hz else (y0, y1, (x0 + x1) / 2)
        c_along, c_across = (cx, cy) if hz else (cy, cx)
        if a0 <= c_along <= a1 and (a1 - a0) <= short_px and abs(pos - c_across) <= long_px:
            mine.append((abs(pos - c_across), a0, a1, x0, y0, x1, y1))
    if not mine:
        return None
    mine.sort()
    _, r0, r1 = mine[0][:3]
    grp = [m for m in mine if abs(m[1] - r0) <= tol and abs(m[2] - r1) <= tol]
    return (min(m[3] for m in grp), min(m[4] for m in grp),
            max(m[5] for m in grp), max(m[6] for m in grp))


def window_candidates(clean, solid, bcs, dpi):
    """Slide label-sized windows (4x6 with a little slack, both orientations) around each large
    barcode and keep positions whose edges run through white space. This finds borderless
    labels even when their internal gaps are wider than the gap to nearby text. Two carrier
    conventions keep it honest: the tracking barcode runs across the label's short side, and
    full-width rules that line up belong to the same label."""
    H, W = clean.shape
    I_ink, I_sol = cv2.integral(clean), cv2.integral(solid)
    rules = long_rules(clean, dpi)

    def S(I, x0, y0, x1, y1):
        return (I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]).astype(np.float64)

    b = max(2, int(0.06 * dpi))
    step = max(2, int(0.03 * dpi))
    out = []
    for (bx0, by0, bx1, by1, a) in bcs:
        if a < 0.8:
            continue
        bw, bh = bx1 - bx0, by1 - by0
        if bw >= 1.8 * bh:
            shapes = ("portrait",)        # bars vertical, code runs left-right
        elif bh >= 1.8 * bw:
            shapes = ("landscape",)       # label is lying on its side
        else:
            shapes = ("portrait", "landscape")  # 2D code: either
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        results = []
        for s in (1.03, 1.07, 1.12, 1.2):  # labels on letter paper are almost always printed actual size
            for shape in shapes:
                wi, hi = (4 * s, 6 * s) if shape == "portrait" else (6 * s, 4 * s)
                w, h = int(wi * dpi), int(hi * dpi)
                if w > W or h > H:
                    continue
                need = [bx0, by0, bx1, by1]
                g = rule_group(rules, shape == "portrait", cx, cy, min(w, h), max(w, h), dpi)
                if g:
                    need = [min(need[0], g[0]), min(need[1], g[1]), max(need[2], g[2]), max(need[3], g[3])]
                xs = np.arange(max(0, need[2] - w), min(need[0], W - w) + 1, step)
                ys = np.arange(max(0, need[3] - h), min(need[1], H - h) + 1, step)
                if not len(xs) or not len(ys):
                    continue
                X, Y = np.meshgrid(xs, ys)
                inside = S(I_ink, X, Y, X + w, Y + h)
                ox0, oy0 = np.maximum(X - b, 0), np.maximum(Y - b, 0)
                ox1, oy1 = np.minimum(X + w + b, W), np.minimum(Y + h + b, H)
                # content that the window edge would slice through (text lines count as solid)
                cut = S(I_sol, ox0, oy0, ox1, oy1) - S(I_sol, X, Y, X + w, Y + h)
                J = inside - 30.0 * cut
                jbest = J.max()
                # of all equally good positions take the middle one, so content isn't flush with an edge
                ties = J >= jbest - 0.002 * abs(jbest)
                mx, my = X[ties].mean(), Y[ties].mean()
                i = int(np.argmin(np.where(ties, (X - mx) ** 2 + (Y - my) ** 2, np.inf)))
                results.append((float(jbest), s, int(X.flat[i]), int(Y.flat[i]), w, h))
        if not results:
            continue
        jmax = max(r[0] for r in results)
        if jmax <= 0:
            continue
        # smallest window that holds nearly as much as the best one (bigger windows tend to
        # pick up stray text such as "Customer Receipt" headings)
        _, s, x, y, w, h = min((r for r in results if r[0] >= 0.85 * jmax), key=lambda r: r[1])
        box = tighten(clean, x, y, x + w, y + h)
        if box:
            out.append(Cand(*box, "win"))
    return out


def tighten(clean, x0, y0, x1, y1):
    """Bounding box of the content inside a box, ignoring anything the box edge slices through."""
    sub = clean[y0:y1, x0:x1]
    if not sub.any():
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(sub, np.ones((5, 5), np.uint8)), connectivity=8)
    h, w = sub.shape
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, cw, ch, _a = st[i]
        keep[i] = not (x <= 0 or y <= 0 or x + cw >= w or y + ch >= h)
    if not keep.any():
        keep[1:] = True
    m = keep[lab] & (sub > 0)
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    return x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1


def score_candidate(c, solid, bcs, dpi):
    wi, hi = (c.x1 - c.x0) / dpi, (c.y1 - c.y0) / dpi
    ratio = max(wi, hi) / max(1e-6, min(wi, hi))
    f_aspect = math.exp(-0.5 * (math.log(ratio / LABEL_RATIO) / 0.13) ** 2)
    f_size = math.exp(-0.5 * (math.log((wi * hi) / LABEL_AREA) / 0.6) ** 2)
    # biggest barcode that sits (mostly) inside the candidate
    best_bc, best_box = 0.0, None
    for (bx0, by0, bx1, by1, a) in bcs:
        iw = min(c.x1, bx1) - max(c.x0, bx0)
        ih = min(c.y1, by1) - max(c.y0, by0)
        if iw > 0 and ih > 0 and iw * ih >= 0.7 * (bx1 - bx0) * (by1 - by0) and a > best_bc:
            best_bc, best_box = a, (bx1 - bx0, by1 - by0)
            c.bc_box = (bx0, by0, bx1, by1)
    c.bc = best_bc
    f_bc = 0.1 + 0.9 * min(1.0, max(0.0, (best_bc - 0.3) / 1.2))
    # carrier tracking barcodes run across the label's short side
    f_orient = 1.0
    if best_box and max(best_box) >= 1.8 * min(best_box) and abs(wi - hi) > 0.15 * max(wi, hi):
        if (best_box[0] > best_box[1]) == (wi > hi):
            f_orient = 0.35
    # isolation: white space in a thin ring around the box (text lines count as solid)
    H, W = solid.shape
    b = max(2, int(0.08 * dpi))
    X0, Y0, X1, Y1 = max(0, c.x0 - b), max(0, c.y0 - b), min(W, c.x1 + b), min(H, c.y1 + b)
    outer = float(solid[Y0:Y1, X0:X1].sum())
    inner = float(solid[c.y0:c.y1, c.x0:c.x1].sum())
    ring_area = (X1 - X0) * (Y1 - Y0) - c.area
    ring = (outer - inner) / ring_area if ring_area > 0 else 0.0
    f_iso = math.exp(-8.0 * max(0.0, ring - 0.03))
    f_kind = 1.25 if c.kind in ("rect", "image") else 1.0
    c.score = f_aspect * f_size * f_bc * f_orient * f_iso * f_kind
    c.detail = (f"{c.kind} {wi:.2f}x{hi:.2f}in aspect={f_aspect:.2f} size={f_size:.2f} "
                f"barcode={best_bc:.2f}sqin({f_bc:.2f}) orient={f_orient:.2f} iso={f_iso:.2f} "
                f"-> {c.score:.3f}")
    return c.score


def detect_labels(gray, dpi, single=False, region=None, verbose=False, extra=()):
    """Return (labels, all_candidates). Boxes are in pixel coords of `gray`.
    `extra`: additional candidates, e.g. where the PDF places an embedded label image."""
    ink = ink_mask(gray)
    clean = remove_guide_lines(ink, dpi)
    k = max(3, int(0.08 * dpi))
    solid = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bcs = barcode_regions(clean, dpi)

    H, W = gray.shape
    extra = [c for c in extra if min(c.x1 - c.x0, c.y1 - c.y0) >= 2.5 * dpi
             and (c.x1 - c.x0) * (c.y1 - c.y0) <= 0.85 * W * H]
    cands = (list(extra) + rect_candidates(ink, dpi) + window_candidates(clean, solid, bcs, dpi)
             + blob_candidates(clean, dpi))
    uniq = []
    for c in sorted(cands, key=lambda c: ({"image": 0, "rect": 1}.get(c.kind, 2), -c.area)):
        if all(c.iou(u) < 0.92 for u in uniq):
            uniq.append(c)
    if region is not None:  # only labels centred in the chosen part of the page
        rx0, ry0, rx1, ry1 = region
        uniq = [c for c in uniq if rx0 <= (c.x0 + c.x1) / 2 <= rx1 and ry0 <= (c.y0 + c.y1) / 2 <= ry1]
    for c in uniq:
        score_candidate(c, solid, bcs, dpi)
    uniq.sort(key=lambda c: -c.score)
    if verbose:
        for c in uniq[:8]:
            print("     cand", c.detail)

    MIN_SCORE = 0.1
    if not uniq or uniq[0].score < MIN_SCORE:
        return [], uniq
    best = uniq[0]
    picked = [best]
    if not single:
        for c in uniq[1:]:
            if c.score < 0.45 * best.score:
                break
            if any(c.inter(p) > 0.1 * min(c.area, p.area) for p in picked):
                continue
            if c.bc < 1.0 or not (0.5 < c.area / best.area < 2.0):
                continue
            picked.append(c)

    # tighten blobs to their ink, pad everything a little
    for c in picked:
        if c.kind not in ("rect", "image"):
            ys, xs = np.nonzero(clean[c.y0:c.y1, c.x0:c.x1])
            if len(xs):
                c.x0, c.x1 = c.x0 + xs.min(), c.x0 + xs.max() + 1
                c.y0, c.y1 = c.y0 + ys.min(), c.y0 + ys.max() + 1
        pad = int({"rect": 0.02, "image": 0.0}.get(c.kind, 0.05) * dpi)
        c.x0, c.y0 = max(0, c.x0 - pad), max(0, c.y0 - pad)
        c.x1, c.y1 = min(W, c.x1 + pad), min(H, c.y1 + pad)

    # reading order: rows top to bottom, then left to right
    picked.sort(key=lambda c: (round(c.y0 / (2 * dpi)), c.x0))
    return picked, uniq


# --------------------------------------------------------------------------- #
# Orientation
# --------------------------------------------------------------------------- #

def text_rotation(page, clip):
    """Rotation (CCW degrees, PyMuPDF show_pdf_page convention) that makes the text upright, or None."""
    votes = {0: 0, 90: 0, 180: 0, 270: 0}
    try:
        d = page.get_text("dict", clip=clip)
    except Exception:
        return None
    for b in d.get("blocks", []):
        for ln in b.get("lines", []):
            n = sum(len(s["text"].strip()) for s in ln["spans"])
            votes[dir_to_rotation(*ln["dir"])] += n
    if sum(votes.values()) < 8:
        return None
    return max(votes, key=votes.get)


def dir_to_rotation(dx, dy):
    """Writing direction (PyMuPDF coords, y down) -> CCW turn that makes it read left-to-right."""
    if abs(dx) >= abs(dy):
        return 0 if dx > 0 else 180
    return 90 if dy > 0 else 270


def barcode_rotation(c, target_portrait):
    """No text to go by (scans, label images): carrier labels (USPS, UPS, FedEx) put the big
    tracking barcode in their lower half, so turn the label until it is there."""
    if not c.bc_box:
        return None
    bx0, by0, bx1, by1 = c.bc_box
    u = ((bx0 + bx1) / 2 - c.x0) / max(1, c.x1 - c.x0)
    v = ((by0 + by1) / 2 - c.y0) / max(1, c.y1 - c.y0)
    w, h = c.x1 - c.x0, c.y1 - c.y0
    # where the barcode centre lands (v') after each CCW turn
    after = {0: v, 90: 1 - u, 180: 1 - v, 270: u}
    shapes = (0, 180) if (h >= w) == target_portrait else (90, 270)
    best = max(shapes, key=lambda r: after[r])
    if after[best] < 0.6:  # not clearly in one half: leave it as is
        return None
    if best in (0, 180) and after[0] >= 0.4:
        return 0  # only flip upright-shaped labels when clearly upside down
    return best


def choose_rotation(w, h, auto_rot, forced, target_portrait):
    if forced is not None:
        return forced
    rot = auto_rot if auto_rot is not None else 0
    rw, rh = (h, w) if rot in (90, 270) else (w, h)
    if (rh >= rw) != target_portrait:  # still the wrong shape for the paper: quarter turn
        rot = (rot + 90) % 360 if auto_rot is None else (rot + 270) % 360
    return rot


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def fitted_rect(page_w, page_h, margin, cw, ch, no_upscale=False):
    aw, ah = page_w - 2 * margin, page_h - 2 * margin
    s = min(aw / cw, ah / ch)
    if no_upscale:
        s = min(s, 1.0)
    w, h = cw * s, ch * s
    x0, y0 = (page_w - w) / 2, (page_h - h) / 2
    return pymupdf.Rect(x0, y0, x0 + w, y0 + h), s


def to_bw(gray, dpi):
    """Clean a scan for thermal printing: flatten paper shading, then pure black/white
    (grey paper would otherwise print as a dither pattern)."""
    f = 0.125
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    k = max(3, int(1.5 * dpi * f))  # wider than any solid block on a label (e.g. the USPS "P")
    paper = cv2.medianBlur(cv2.dilate(small, np.ones((k, k), np.uint8)), 5)
    paper = cv2.resize(paper, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    norm = cv2.divide(gray, np.maximum(paper, 1), scale=255)
    norm = cv2.GaussianBlur(norm, (3, 3), 0)
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw


def png_bytes(arr):
    ok, buf = cv2.imencode(".png", arr)
    return buf.tobytes()


def parse_size(s):
    s = s.lower().replace(" ", "")
    unit = 72.0
    if s.endswith("mm"):
        unit, s = 72 / 25.4, s[:-2]
    elif s.endswith("in"):
        s = s[:-2]
    a, b = s.split("x")
    return float(a) * unit, float(b) * unit


def parse_region(s, page_w_in, page_h_in):
    """Region keyword or 'x0,y0,x1,y1' in inches -> fractions box (fx0, fy0, fx1, fy1)."""
    named = {
        "full": (0, 0, 1, 1), "top": (0, 0, 1, .5), "bottom": (0, .5, 1, 1),
        "left": (0, 0, .5, 1), "right": (.5, 0, 1, 1),
        "top-left": (0, 0, .5, .5), "top-right": (.5, 0, 1, .5),
        "bottom-left": (0, .5, .5, 1), "bottom-right": (.5, .5, 1, 1),
    }
    if s in named:
        return named[s], False
    x0, y0, x1, y1 = (float(v) for v in s.split(","))
    return (x0 / page_w_in, y0 / page_h_in, x1 / page_w_in, y1 / page_h_in), True


def save_debug(path, gray, picked, cands, dpi):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for c in cands[:12]:
        cv2.rectangle(vis, (c.x0, c.y0), (c.x1, c.y1), (180, 180, 180), 1)
    for i, c in enumerate(picked):
        cv2.rectangle(vis, (c.x0, c.y0), (c.x1, c.y1), (0, 170, 0), 4)
        cv2.putText(vis, f"label {i + 1}  {c.score:.2f}", (c.x0 + 6, c.y0 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 0), 2)
    cv2.imwrite(path, vis)


def process_file(path, out_doc, args, log):
    """Append 4x6 pages for every label found in `path` to out_doc. Returns label count."""
    stem = os.path.splitext(path)[0]
    tw, th = args.page_size
    target_portrait = th >= tw
    margin = args.margin * 72
    found = 0
    ext = os.path.splitext(path)[1].lower()

    if ext in IMAGE_EXTS:
        full = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if full is None:
            log(f"  ! could not read image {path}")
            return 0
        H0, W0 = full.shape
        src_dpi = max(W0 / 8.5, H0 / 11.0) if args.image_dpi is None else args.image_dpi
        scale = DET_DPI / src_dpi
        gray = cv2.resize(full, (max(1, int(W0 * scale)), max(1, int(H0 * scale))), interpolation=cv2.INTER_AREA)
        pages = [(None, gray, src_dpi, full)]
    else:
        try:
            doc = pymupdf.open(path)
        except Exception as e:
            log(f"  ! could not open {path}: {e}")
            return 0
        if doc.needs_pass:
            log(f"  ! {path} is password protected")
            return 0
        pages = []
        for pg in doc:
            if pg.rotation:
                pg.remove_rotation()  # bake /Rotate so page coords == what you see
            pix = pg.get_pixmap(dpi=DET_DPI, colorspace=pymupdf.csGRAY, alpha=False)
            gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()
            pages.append((pg, gray, None, None))
        _KEEP_OPEN.append(doc)  # source must outlive the output document

    for pno, (pg, gray, src_dpi, full) in enumerate(pages):
        H, W = gray.shape
        w_in, h_in = W / DET_DPI, H / DET_DPI
        tag = f"page {pno + 1}" if len(pages) > 1 or pg is not None else "image"

        # already label-sized? use the whole page
        lo, hi = sorted((w_in, h_in))
        tlo, thi = sorted((tw / 72, th / 72))
        if abs(lo - tlo) < 0.35 and abs(hi - thi) < 0.5 and not args.region:
            boxes = [Cand(0, 0, W, H, "page")]
            log(f"  {tag}: already label-sized, using the whole page")
        else:
            region_px, exact = None, False
            if args.region:
                (fx0, fy0, fx1, fy1), exact = parse_region(args.region, w_in, h_in)
                region_px = (int(fx0 * W), int(fy0 * H), int(fx1 * W), int(fy1 * H))
            if exact:
                boxes = [Cand(*region_px, "manual")]
            else:
                extra = []
                if pg is not None:  # where the PDF places embedded images (often the label itself)
                    k = DET_DPI / 72.0
                    for info in pg.get_image_info():
                        r = pymupdf.Rect(info["bbox"]) & pg.rect
                        if r.is_empty:
                            continue
                        a, b_ = info["transform"][0], info["transform"][1]
                        extra.append(Cand((r.x0 - pg.rect.x0) * k, (r.y0 - pg.rect.y0) * k,
                                          (r.x1 - pg.rect.x0) * k, (r.y1 - pg.rect.y0) * k,
                                          "image", rot=dir_to_rotation(a, b_)))
                boxes, cands = detect_labels(gray, DET_DPI, single=args.single, region=region_px,
                                             verbose=args.verbose, extra=extra)
                if args.debug:
                    dbg = f"{stem}_p{pno + 1}_detect.png"
                    save_debug(dbg, gray, boxes, cands, DET_DPI)
                    log(f"  {tag}: debug image -> {dbg}")
                if not boxes and region_px is not None:
                    # nothing label-like in the chosen area: take all its content
                    ys, xs = np.nonzero(remove_guide_lines(ink_mask(gray), DET_DPI)[
                        region_px[1]:region_px[3], region_px[0]:region_px[2]])
                    if len(xs):
                        p = int(0.05 * DET_DPI)
                        boxes = [Cand(region_px[0] + xs.min() - p, region_px[1] + ys.min() - p,
                                      region_px[0] + xs.max() + p, region_px[1] + ys.max() + p, "region")]
            if not boxes:
                log(f"  {tag}: no shipping label found - skipped")
                continue

        for c in boxes:
            if pg is not None:  # ---- PDF: vector crop
                k = 72.0 / DET_DPI
                r0 = pg.rect
                clip = pymupdf.Rect(r0.x0 + c.x0 * k, r0.y0 + c.y0 * k,
                                    r0.x0 + c.x1 * k, r0.y0 + c.y1 * k) & r0
                auto = None
                if args.rotate is None:
                    auto = text_rotation(pg, clip)
                    if auto is None:
                        auto = c.rot if c.rot is not None else barcode_rotation(c, target_portrait)
                rot = choose_rotation(clip.width, clip.height, auto, args.rotate, target_portrait)
                cw, ch = (clip.height, clip.width) if rot in (90, 270) else (clip.width, clip.height)
                out_pg = out_doc.new_page(width=tw, height=th)
                dest, s = fitted_rect(tw, th, margin, cw, ch, args.no_upscale)
                if args.bw:
                    pix = pg.get_pixmap(dpi=300, clip=clip, colorspace=pymupdf.csGRAY, alpha=False)
                    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
                    arr = np.ascontiguousarray(np.rot90(to_bw(arr, 300), rot // 90))
                    out_pg.insert_image(dest, stream=png_bytes(arr))
                else:
                    out_pg.show_pdf_page(dest, pg.parent, pg.number, clip=clip, rotate=rot)
                size_txt = f"{clip.width / 72:.2f}x{clip.height / 72:.2f}in"
            else:  # ---- image: crop at full resolution
                f = src_dpi / DET_DPI
                crop = full[int(c.y0 * f):int(c.y1 * f), int(c.x0 * f):int(c.x1 * f)]
                auto = barcode_rotation(c, target_portrait) if args.rotate is None else None
                rot = choose_rotation(crop.shape[1], crop.shape[0], auto, args.rotate, target_portrait)
                if not args.keep_gray:
                    crop = to_bw(crop, src_dpi)
                crop = np.ascontiguousarray(np.rot90(crop, rot // 90))
                out_pg = out_doc.new_page(width=tw, height=th)
                pt = 72.0 / src_dpi  # image pixels -> points
                dest, s = fitted_rect(tw, th, margin, crop.shape[1] * pt, crop.shape[0] * pt, args.no_upscale)
                out_pg.insert_image(dest, stream=png_bytes(crop))
                size_txt = f"{(c.x1 - c.x0) / DET_DPI:.2f}x{(c.y1 - c.y0) / DET_DPI:.2f}in"
            found += 1
            how = {"rect": "bordered label", "blob": "label", "win": "label", "image": "label image",
                   "page": "whole page", "manual": "manual region",
                   "region": "region content"}.get(c.kind, c.kind)
            log(f"  {tag}: {how} {size_txt}, rotated {rot}\u00b0, scaled {s * 100:.0f}%")
    return found


def open_file(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


def pick_files_gui():
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None
    root = tk.Tk(); root.withdraw()
    files = filedialog.askopenfilenames(
        title="Choose shipping label PDFs or images",
        filetypes=[("Labels", "*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp"), ("All files", "*.*")])
    root.destroy()
    return list(files)


def gui_message(title, text, error=False):
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk(); root.withdraw()
        (messagebox.showerror if error else messagebox.showinfo)(title, text)
        root.destroy()
    except Exception:
        print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Find the shipping label on a letter-size page and export it as a 4x6 PDF.")
    ap.add_argument("inputs", nargs="*", help="PDF or image files (no arguments: open a file picker)")
    ap.add_argument("-o", "--output", help="output PDF (with several inputs, combines them into this one file)")
    ap.add_argument("--size", default="4x6", help="label size, e.g. 4x6 (inches) or 100x150mm  [4x6]")
    ap.add_argument("--margin", type=float, default=0.05, help="white margin in inches  [0.05]")
    ap.add_argument("--no-upscale", action="store_true", help="never enlarge, only shrink to fit")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270],
                    help="force a turn instead of auto: 90 = quarter turn counter-clockwise, "
                         "270 = quarter turn clockwise")
    ap.add_argument("--region", help="pick the label in part of the page: top, bottom, left, right, "
                                     "top-left, top-right, bottom-left, bottom-right; or crop exactly "
                                     "x0,y0,x1,y1 (inches from the top-left corner)")
    ap.add_argument("--single", action="store_true", help="at most one label per page")
    ap.add_argument("--bw", action="store_true", help="PDF input: rasterize at 300 dpi pure black/white "
                                                      "(helps faint scanned PDFs)")
    ap.add_argument("--keep-gray", action="store_true", help="image input: keep grey levels instead of "
                                                             "cleaning to black/white")
    ap.add_argument("--image-dpi", type=float, help="image input: its resolution (default: assume the "
                                                    "image is a whole 8.5x11 page)")
    ap.add_argument("--open", action="store_true", help="open the result when done")
    ap.add_argument("--debug", action="store_true", help="save a PNG per page showing what was detected")
    ap.add_argument("-v", "--verbose", action="store_true", help="print candidate scores")
    args = ap.parse_args(argv)
    args.page_size = parse_size(args.size)

    gui = False
    if not args.inputs:
        files = pick_files_gui()
        if not files:
            ap.print_help()
            return 1
        args.inputs, args.open, gui = files, True, True

    lines = []
    def log(msg):
        lines.append(msg)
        print(msg)

    jobs = []  # (inputs, output)
    if args.output or len(args.inputs) == 1:
        out = args.output or os.path.splitext(args.inputs[0])[0] + "_4x6.pdf"
        jobs.append((args.inputs, out))
    else:
        for p in args.inputs:
            jobs.append(([p], os.path.splitext(p)[0] + "_4x6.pdf"))

    written = []
    for inputs, out in jobs:
        out_doc = pymupdf.open()
        total = 0
        for p in inputs:
            log(f"{os.path.basename(p)}")
            total += process_file(p, out_doc, args, log)
        if total:
            out_doc.save(out, garbage=3, deflate=True)
            log(f"  -> {out}  ({total} label{'s' if total != 1 else ''})")
            written.append(out)
        else:
            log("  -> nothing written (no label found; try --region top / --debug)")
        out_doc.close()

    if args.open:
        for w in written:
            open_file(w)
    if gui:
        gui_message("label4x6", "\n".join(lines[-40:]), error=not written)
    return 0 if written else 2


if __name__ == "__main__":
    sys.exit(main())
