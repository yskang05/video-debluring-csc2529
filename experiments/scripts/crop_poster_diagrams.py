"""Cut the architecture and data-generation diagrams out of the poster PDF as vector PDFs for the report.

Usage (repo root): python experiments/scripts/crop_poster_diagrams.py
Boxes are the poster shapes' bounding boxes in points (from CSC2529-FinalPoster_v3.pptx, 24 x 36 in page).
"""
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject

POSTER = "experiments/poster/CSC2529-FinalPoster_v3_preview.pdf"
PAGE_H = 2592.0
# name: (left, top, width, height) in points, top-left origin
BOXES = {"architecture": (620, 1069, 1070, 326), "datagen": (640, 568, 735, 258)}

for name, (x, y, w, h) in BOXES.items():
    page = PdfReader(POSTER).pages[0]
    box = RectangleObject([x, PAGE_H - y - h, x + w, PAGE_H - y])
    page.mediabox = box
    page.cropbox = box
    out = PdfWriter()
    out.add_page(page)
    with open(f"report/figures/{name}.pdf", "wb") as f:
        out.write(f)
    print("wrote", f"report/figures/{name}.pdf")
