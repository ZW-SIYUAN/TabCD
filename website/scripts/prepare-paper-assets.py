"""Copy the VLDB submission PDF and render its project-page figures."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

import fitz


ROOT = Path(__file__).resolve().parents[1]
PAPER_NAME = "TabCD-VLDB2027.pdf"
AUTHORS = ["Zhili Wang", "Heitor Murilo Gomes", "Xingquan Zhu", "Yi He"]

# Coordinates for this 14-page submission. Captions are accessible HTML.
CROPS = {
    "method.png": {"page": 7, "rect": [53.5, 82, 559, 271], "figure": "6"},
    "validity.png": {"page": 10, "rect": [53.5, 87.5, 297, 176.5], "figure": "8, upper panel"},
    "quality.png": {"page": 10, "rect": [317.5, 241, 559, 335.5], "figure": "9"},
    "adaptability.png": {"page": 12, "rect": [53.5, 232, 559, 348], "figure": "11"},
}


def prepare(source):
    public = ROOT / "public"
    assets = ROOT / "src" / "assets" / "paper"
    public.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    with fitz.open(source) as pdf:
        first_page = pdf[0].get_text()
        assert len(pdf) == 14 and "From Rules to Rows" in first_page
        assert "PVLDB Artifact Availability" in first_page
        assert all(author in first_page for author in AUTHORS)
        for crop in CROPS.values():
            page = pdf[crop["page"] - 1]
            figure_number = crop["figure"].split(",")[0]
            assert page.search_for(f"Figure {figure_number}:")

        output = public / PAPER_NAME
        if source.resolve() != output.resolve():
            shutil.copyfile(source, output)
        assert source.read_bytes() == output.read_bytes()

        for name, crop in CROPS.items():
            page = pdf[crop["page"] - 1]
            raster = page.get_pixmap(matrix=fitz.Matrix(4, 4), clip=fitz.Rect(crop["rect"]), alpha=False)
            destination = assets / name
            raster.save(destination)
            crop["rendered_pixels"] = [raster.width, raster.height]
            crop["sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()

        record = {
            "authoritative_input": "VLDB 2027 submission PDF",
            "public_pdf": PAPER_NAME,
            "pdf_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "pdf_pages": len(pdf),
            "authors": AUTHORS,
            "figures": CROPS,
            "notes": "Direct PDF renders of the submitted figures.",
        }

    (ROOT / "PAPER_PROVENANCE.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"pdf_pages": record["pdf_pages"], "pdf_sha256": record["pdf_sha256"],
                      "figures": list(CROPS)}))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/prepare-paper-assets.py /path/to/TabCD-VLDB2027.pdf")
    prepare(Path(sys.argv[1]))
