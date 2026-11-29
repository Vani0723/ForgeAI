"""Build the demo document folders from the synthesized sources.

  python demos/build_demo_docs.py

* renders demos/*/source/*.txt (LLM-synthesized policy text, see SYNTHESIS.md) to PDF in demos/*/docs/
* generates the ship-spares catalogue CSV (seeded, reproducible)
* builds demos/hr_policy/docs_v2/ - a changed policy set used to demonstrate regression mode
"""
from __future__ import annotations

import csv
import random
import re
import shutil
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

HERE = Path(__file__).resolve().parent


def render_pdf(src: Path, dst: Path) -> None:
    styles = getSampleStyleSheet()
    story = []
    for block in src.read_text(encoding="utf-8").split("\n"):
        line = block.strip()
        if not line:
            story.append(Spacer(1, 0.2 * cm))
            continue
        line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if line.startswith("# "):
            story.append(Paragraph(line[2:], styles["Title"]))
        elif line.startswith("## "):
            story.append(Paragraph(line[3:], styles["Heading2"]))
        else:
            story.append(Paragraph(line, styles["BodyText"]))
    dst.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(dst), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=2 * cm, bottomMargin=2 * cm, title=src.stem).build(story)


EQUIPMENT = {
    "Main Engine ME-6S50": [("Fuel injection valve", "high", 1850), ("Exhaust valve spindle", "high", 6400),
                            ("Piston ring set", "high", 2950), ("Cylinder liner O-ring kit", "medium", 210),
                            ("Starting air valve", "medium", 3100), ("Fuel pump plunger and barrel", "high", 4750)],
    "Auxiliary Generator AG-L23": [("Turbocharger cartridge", "high", 9800), ("Fuel injector nozzle", "medium", 340),
                                   ("Lube oil filter element", "low", 45), ("Cylinder head gasket", "medium", 120),
                                   ("Governor actuator", "high", 5200)],
    "Fuel Oil Purifier FP-500": [("Bowl disc stack", "medium", 2600), ("Purifier gravity disc set", "low", 180),
                                 ("Main seal ring kit", "medium", 260), ("Operating water solenoid valve", "medium", 690)],
    "Ballast Pump BP-300": [("Mechanical seal", "high", 1450), ("Impeller", "medium", 2100), ("Wear ring", "low", 310),
                            ("Pump shaft bearing", "medium", 240)],
    "Air Compressor AC-2": [("Valve plate assembly", "medium", 780), ("Piston ring kit", "low", 150),
                            ("Unloader valve", "medium", 420), ("Safety relief valve", "high", 560)],
    "Steering Gear SG-H4": [("Hydraulic pump seal kit", "high", 980), ("Rudder actuator O-ring set", "medium", 330),
                            ("Hydraulic filter element", "low", 95)],
    "Oil-Fired Boiler OB-1": [("Burner nozzle", "medium", 410), ("Flame scanner", "high", 1250),
                              ("Ignition electrode", "low", 85), ("Water level gauge glass", "medium", 140)],
}
MAKERS = {"Main Engine ME-6S50": "Nordic Diesel Works", "Auxiliary Generator AG-L23": "Hanseatic Power",
          "Fuel Oil Purifier FP-500": "Separon", "Ballast Pump BP-300": "Aquaflow Pumps",
          "Air Compressor AC-2": "Kompressor AG", "Steering Gear SG-H4": "Helmtek", "Oil-Fired Boiler OB-1": "Thermarine"}
WAREHOUSES = ["Rotterdam", "Singapore", "Fujairah"]
SUPPLIERS = ["SUP-01", "SUP-02", "SUP-03"]


def build_catalogue(dst: Path) -> None:
    rng = random.Random(2026)
    rows = []
    n = 1
    for eq, parts in EQUIPMENT.items():
        code = re.sub(r"[^A-Z0-9]", "", eq.split()[-1])[:5]
        for desc, crit, price in parts:
            supplier = rng.choice(SUPPLIERS)
            wh = WAREHOUSES[SUPPLIERS.index(supplier)] if rng.random() < 0.7 else rng.choice(WAREHOUSES)
            stock = rng.choice([0, 1, 1, 2, 3, 4, 5, 6, 8, 12]) if crit != "low" else rng.choice([4, 10, 15, 20, 30])
            lead = {"SUP-01": rng.choice([14, 21, 28]), "SUP-02": rng.choice([7, 10, 14]),
                    "SUP-03": rng.choice([10, 21, 35])}[supplier]
            rows.append({"part_no": f"MMS-{code}-{n:03d}", "description": desc, "equipment": eq, "maker": MAKERS[eq],
                         "unit_price_usd": f"{price * rng.choice([1, 1, 1.05, 0.95]):.2f}", "stock_qty": stock,
                         "warehouse": wh, "lead_time_days": lead, "supplier_id": supplier, "criticality": crit})
            n += 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build_hr_v2() -> None:
    """Policy update for regression mode: annual leave 24 -> 26 days, carry-over 8 -> 5 days, hotel cap changed."""
    v2 = HERE / "hr_policy" / "docs_v2"
    if v2.exists():
        shutil.rmtree(v2)
    tmp = HERE / "hr_policy" / "source_v2"
    tmp.mkdir(exist_ok=True)
    leave = (HERE / "hr_policy" / "source" / "leave_policy.txt").read_text(encoding="utf-8")
    leave = (leave.replace("Version 3.2 | Effective 1 January 2026", "Version 4.0 | Effective 1 January 2027")
             .replace("24 working days", "26 working days").replace("Up to 8 days", "Up to 5 days"))
    (tmp / "leave_policy.txt").write_text(leave, encoding="utf-8")
    travel = (HERE / "hr_policy" / "source" / "travel_expense_policy.txt").read_text(encoding="utf-8")
    (tmp / "travel_expense_policy.txt").write_text(travel.replace("USD 220 per night", "USD 240 per night"), encoding="utf-8")
    for src in tmp.glob("*.txt"):
        render_pdf(src, v2 / f"{src.stem}.pdf")
    render_pdf(HERE / "hr_policy" / "source" / "conduct_and_hybrid_work.txt", v2 / "conduct_and_hybrid_work.pdf")


def main() -> None:
    for demo in ("hr_policy", "ship_spares"):
        docs = HERE / demo / "docs"
        for src in (HERE / demo / "source").glob("*.txt"):
            render_pdf(src, docs / f"{src.stem}.pdf")
            print("pdf ", docs / f"{src.stem}.pdf")
    build_catalogue(HERE / "ship_spares" / "docs" / "spares_catalogue.csv")
    print("csv ", HERE / "ship_spares" / "docs" / "spares_catalogue.csv")
    build_hr_v2()
    print("v2  ", HERE / "hr_policy" / "docs_v2")


if __name__ == "__main__":
    main()
