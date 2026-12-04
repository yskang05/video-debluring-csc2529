"""Re-lay out CSC2529-FinalPoster_v2.pptx -> v3: align right-column panels, enlarge dataset/architecture/result figures."""
import sys

from pptx import Presentation
from pptx.util import Inches, Pt

SRC, DST, CH = sys.argv[1], sys.argv[2], sys.argv[3]  # CH = folder with poster chart PNGs
p = Presentation(SRC)
sl = p.slides[0]
I = lambda v: int(Inches(v))  # noqa: E731
by_id = {}


def index(shapes):
    for s in shapes:
        by_id[s.shape_id] = s
        if s.shape_type == 6:
            index(s.shapes)


index(sl.shapes)
inch = lambda e: e / 914400  # noqa: E731


def place(sid: int, x: float, y: float, w: float | None = None, h: float | None = None) -> None:
    s = by_id[sid]
    s.left, s.top = I(x), I(y)
    if w is not None:
        s.width = I(w)
    if h is not None:
        s.height = I(h)


def scale_group(sid: int, x: float, y: float, w: float) -> float:
    """Move a top-level group to (x, y) and scale it uniformly to width w; returns the scale factor."""
    s = by_id[sid]
    k = w / inch(s.width)
    h = inch(s.height) * k
    s.left, s.top, s.width, s.height = I(x), I(y), I(w), I(h)
    return k


def flatten_group(sid: int) -> None:
    """Make a group's child coordinates equal slide coordinates (off=chOff, ext=chExt), keeping visuals."""
    g = by_id[sid]
    xf = g._element.grpSpPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}xfrm")
    ns = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    off, ext, choff, chext = (xf.find(ns + t) for t in ("off", "ext", "chOff", "chExt"))
    ox, oy = int(off.get("x")), int(off.get("y"))
    ex, ey = int(ext.get("cx")), int(ext.get("cy"))
    cx, cy, cw, chh = int(choff.get("x")), int(choff.get("y")), int(chext.get("cx")), int(chext.get("cy"))
    sx, sy = ex / cw, ey / chh
    for c in g.shapes:
        c.left = int(ox + (c.left - cx) * sx)
        c.top = int(oy + (c.top - cy) * sy)
        c.width, c.height = int(c.width * sx), int(c.height * sy)


def refit_group(sid: int) -> None:
    """Set a (flattened) group's frame to the bounding box of its children."""
    g = by_id[sid]
    xs = [c.left for c in g.shapes]; ys = [c.top for c in g.shapes]
    xe = [c.left + c.width for c in g.shapes]; ye = [c.top + c.height for c in g.shapes]
    ns = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    xf = g._element.grpSpPr.find(ns + "xfrm")
    for t in ("off", "chOff"):
        xf.find(ns + t).set("x", str(min(xs))); xf.find(ns + t).set("y", str(min(ys)))
    for t in ("ext", "chExt"):
        xf.find(ns + t).set("cx", str(max(xe) - min(xs))); xf.find(ns + t).set("cy", str(max(ye) - min(ys)))


def font(sid: int, pt: float) -> None:
    for para in by_id[sid].text_frame.paragraphs:
        for r in para.runs:
            r.font.size = Pt(pt)


CAP = 22  # caption size for image labels (reference poster uses ~24 pt; body text here is 28 pt)
# ---------------- columns ----------------
RX, RW = 8.42, 15.25          # right column panel
IX, IW = RX + 0.22, RW - 0.44  # inner content
TOP_NT = 4.26

# ---------------- New Technique ----------------
place(28, RX, TOP_NT, RW)                     # panel (height set below)
place(14341, RX, TOP_NT + 0.02, RW)           # "New Technique" title, centred over full panel
# Layout: [dataset paragraph] over [render->average diagram, 85%, bottom-left anchored]  |  thumbnails column
PW = float(sys.argv[4]) if len(sys.argv) > 4 else 8.8        # dataset paragraph width (in)
THUMB = float(sys.argv[5]) if len(sys.argv) > 5 else 2.15    # thumbnail image size (in)
DIAG_W, DIAG_BOTTOM = 11.56 * 0.9, 11.42                     # 10% smaller, same bottom-left corner as before
LBL_W, TG = 1.55, 0.18                                       # thumbnail caption width (left of image), gap
import copy
from pptx.enum.text import MSO_ANCHOR


def two_lines(sid: int, first: str, second: str) -> None:
    """Rewrite a one-paragraph label as 'first<br>second', keeping the run formatting."""
    para = by_id[sid].text_frame.paragraphs[0]
    r0 = para.runs[0]
    for r in para.runs[1:]:
        r._r.getparent().remove(r._r)
    r0.text = first
    if second:
        para.add_line_break()
        r1 = copy.deepcopy(r0._r)
        r1.find("{http://schemas.openxmlformats.org/drawingml/2006/main}t").text = second
        para._p.append(r1) if para._p.find("{http://schemas.openxmlformats.org/drawingml/2006/main}endParaRPr") is None \
            else para._p.find("{http://schemas.openxmlformats.org/drawingml/2006/main}endParaRPr").addprevious(r1)


# thumbnails: caption to the left of each image (right-aligned, vertically centred), stacked on the right edge
flatten_group(14598)
col_x = IX + IW - (LBL_W + 0.1 + THUMB)
ty = 4.95
for sg_id, pic_id, lbl_id, (l1, l2) in ((496, 490, 492, ("Depth", "")), (497, 488, 493, ("Blurred", "frame")),
                                         (498, 486, 494, ("Sharp GT", "frame"))):
    flatten_group(sg_id)
    place(pic_id, col_x + LBL_W + 0.1, ty, THUMB, THUMB)
    two_lines(lbl_id, l1, l2)
    place(lbl_id, col_x, ty, LBL_W, THUMB)
    tf = by_id[lbl_id].text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for para in tf.paragraphs:
        para.alignment = 3  # right
        for r in para.runs:
            r.font.size = Pt(CAP)
    refit_group(sg_id)
    ty += THUMB + TG
refit_group(14598)
right_bottom = ty - TG
# diagram: drop the exposure bracket + label (stated in the text), bigger captions, scale to 85%
flatten_group(41)
for sid in (461, 462, 463, 464):
    el = by_id[sid]._element
    el.getparent().remove(el)
for sid, sizes in ((44, (20, 20)), (460, (22,)), (466, (20,)), (483, (22, 18))):
    for para, pt in zip(by_id[sid].text_frame.paragraphs, sizes):
        for r in para.runs:
            r.font.size = Pt(pt)
refit_group(41)
g = by_id[41]
dh = DIAG_W * inch(g.height) / inch(g.width)
scale_group(41, IX, DIAG_BOTTOM - dh, DIAG_W)
place(14347, IX, 5.0, PW)                      # dataset paragraph, narrower, fills down to the diagram
left_bottom = DIAG_BOTTOM
arch_txt_y = max(left_bottom, right_bottom) + 0.15
print(f"paragraph {PW} in wide, room {DIAG_BOTTOM - dh - 5.0:.2f} in tall; diagram {DIAG_W:.2f}x{dh:.2f} "
      f"top {DIAG_BOTTOM - dh:.2f}; thumbs {THUMB} in, column x {col_x:.2f}, bottom {right_bottom:.2f}")
place(484, IX, arch_txt_y, IW)                 # "Extend deblur architecture" text
arch_y = arch_txt_y + 3.0

# architecture group + the loose shapes drawn on top of it: same affine map
A = by_id[14447]
ax0, ay0, aw0 = inch(A.left), inch(A.top), inch(A.width)
ka = scale_group(14447, IX + 0.05, arch_y, IW - 0.1)
for sid in (14597, 14599, 14600, 14601):
    s = by_id[sid]
    nx = IX + 0.05 + (inch(s.left) - ax0) * ka
    ny = arch_y + (inch(s.top) - ay0) * ka
    s.left, s.top, s.width, s.height = I(nx), I(ny), int(s.width * ka), int(s.height * ka)
nt_bottom = arch_y + inch(A.height) + 0.32
by_id[28].height = I(nt_bottom - TOP_NT)

# ---------------- Experimental Results ----------------
RT = nt_bottom + 0.2
RB = 35.75  # align with the References panel bottom
place(453, RX, RT, RW, RB - RT)
place(14345, RX, RT + 0.02, RW)
y = RT + 0.72
BW, LW, GAP = 4.5, 5.45, 0.2
place(14352, IX, y, 2 * BW + GAP)              # "1. Effect of each modality"
place(14608, IX + 2 * BW + 2 * GAP, y, LW)     # "2. Effect of temporal context"
y += 0.5
CH_H = 3.6
# replace old chart images
for sid in (14607, 14612):
    el = by_id[sid]._element
    el.getparent().remove(el)
sl.shapes.add_picture(f"{CH}/modality_psnr.png", I(IX), I(y), I(BW), I(CH_H))
sl.shapes.add_picture(f"{CH}/modality_ssim.png", I(IX + BW + GAP), I(y), I(BW), I(CH_H))
sl.shapes.add_picture(f"{CH}/temporal_psnr.png", I(IX + 2 * BW + 2 * GAP), I(y), I(LW), I(CH_H))
y += CH_H + 0.2

place(14610, IX, y, 6)                         # "3. Qualitative results"
y += 0.5
LAB = 0.44
# LIBERO block: 4 columns, Isaac block: 3 columns (top: input/depth/GT small; bottom: 2 large)
s = 2.25; gx = 0.08
lib_w = 4 * s + 3 * gx
place(14636, IX, y, lib_w)                     # "(1) LIBERO test set"
iso_x = IX + lib_w + 0.35
iso_w = IX + IW - iso_x
place(14638, iso_x, y, iso_w)                  # "(2) Unseen scenes - Isaac Lab"
for t in (14636, 14638):
    by_id[t].text_frame.paragraphs[0].alignment = 2  # centre
y += 0.45
flatten_group(14637)
cx = lambda c: IX + c * (s + gx)  # noqa: E731
lib = {14614: (0, 0), 14626: (1, 0), 14616: (2, 0), 14618: (3, 0), 14624: (0.5, 1), 14620: (2, 1), 14622: (3, 1)}
for sid, (c, r) in lib.items():
    place(sid, cx(c), y + r * (s + LAB + 0.05), s, s)
lab = {14627: (0, 0), 14630: (2, 0), 14632: (3, 0), 14635: (0.5, 1), 14633: (2, 1), 14634: (3, 1)}
for sid, (c, r) in lab.items():
    place(sid, cx(c), y + s + 0.02 + r * (s + LAB + 0.05), s, LAB)
    by_id[sid].text_frame.paragraphs[0].alignment = 2
    font(sid, CAP)
refit_group(14637)
# Isaac
ts = (iso_w - 2 * gx) / 3
for i, sid in enumerate((14642, 14640, 14648)):           # input, depth, GT
    place(sid, iso_x + i * (ts + gx), y, ts, ts)
for i, sid in enumerate((14649, None, 14651)):
    if sid:
        place(sid, iso_x + i * (ts + gx), y + ts + 0.02, ts, LAB)
        by_id[sid].text_frame.paragraphs[0].alignment = 2
        font(sid, CAP)
bs = (iso_w - gx) / 2
by = y + ts + LAB + 0.1
bs = min(bs, (y + 2 * (s + LAB + 0.05) - 0.8) - by)
bx = iso_x + (iso_w - 2 * bs - gx) / 2
for i, sid in enumerate((14646, 14644)):                 # RGB only, RGB-D-K
    place(sid, bx + i * (bs + gx), by, bs, bs)
for i, sid in enumerate((14652, 14653)):
    place(sid, bx + i * (bs + gx) - 0.1, by + bs + 0.02, bs + 0.2, 0.8)
    by_id[sid].text_frame.paragraphs[0].alignment = 2
    font(sid, CAP)


# "Depth" labels for the two unlabeled depth maps
def add_label(x: float, yy: float, w: float, text: str, like: int) -> None:
    """Clone an existing label (same font, insets, alignment) and set its text/position."""
    import copy
    el = copy.deepcopy(by_id[like]._element)
    sl.shapes._spTree.append(el)
    el.find('.//{http://schemas.openxmlformats.org/presentationml/2006/main}cNvPr').set('id', str(max(by_id) + 1 + len(sl.shapes)))
    tb = sl.shapes[-1]
    tb.left, tb.top, tb.width = I(x), I(yy), I(w)
    runs = tb.text_frame.paragraphs[0].runs
    runs[0].text = text
    for r in runs[1:]:
        r.text = ""
    for r in runs:
        r.font.size = Pt(CAP)


add_label(cx(1), y + s + 0.02, s, "Depth", 14627)
add_label(iso_x + ts + gx, y + ts + 0.02, ts, "Depth", 14649)
y += 2 * (s + LAB + 0.05) + 0.1

place(14654, IX, y, IW, RB - 0.15 - y)         # Discussion
print(f"NT bottom {nt_bottom:.2f}, results top {RT:.2f}, discussion y {y:.2f} (room {RB - 0.15 - y:.2f} in)")
p.save(DST)
