# Shelf-Vision: Enterprise Retail Execution & Shelf Audit Engine (AB InBev Edition)

A two-stage hybrid computer vision pipeline built as a modern, zero-retraining alternative to **Trax** and **EasyPicky**. Designed for beverage/FMCG retail execution across **ambient shelves**, **branded coolers**, and **floor displays**, with deterministic **Share of Shelf (SOS %)**, **Cooler Purity %**, and **Hectolitre (HL)** volume analytics.

## Architecture

```text
[Field Rep Photo + GPS (lat, lon) + Outlet ID]
                      │
                      ▼
┌────────────────────────────────────────────────────────────────────┐
│ GATE 1: QUALITY & GEOFENCE GATE (<50ms Local)                      │
│  • OpenCV Laplacian Blur & Brightness Check (rejects bad photos)   │
│  • Haversine GPS Geofence (<= 150m from Outlet Master coordinates) │
└────────────────────────────────────────────────────────────────────┘
                      │
                      ▼
┌────────────────────────────────────────────────────────────────────┐
│ STAGE 1: CLASS-AGNOSTIC OBJECT DETECTOR (YOLOv8 Local CPU)         │
│  • Detects exposed bottles/cans -> exact [x1, y1, x2, y2] boxes    │
│  • Clusters shelf rows + draws Set-of-Mark (SoM) tags [1], [2]...  │
└────────────────────────────────────────────────────────────────────┘
                      │ (Adaptive Routing: SoM for shelves, clean image for crates/displays)
                      ▼
┌────────────────────────────────────────────────────────────────────┐
│ STAGE 2: ZERO-SHOT ASSET & BRAND CLASSIFIER (Gemini Vision)        │
│  • Classifies Asset: AMBIENT_SHELF | BRANDED_COOLER | FLOOR_DISPLAY│
│  • Identifies AB InBev vs. Competitor SKUs, POSM, and Price OCR    │
└────────────────────────────────────────────────────────────────────┘
                      │ (Strict Pydantic Schema)
                      ▼
┌────────────────────────────────────────────────────────────────────┐
│ STAGE 3: DETERMINISTIC COMMERCIAL ANALYTICS (Pure Python)          │
│  • Share of Shelf (SOS %) & Eye-Level Golden Zone Share            │
│  • Exact Bottle Count & Volume in Hectolitres (HL)                 │
│  • Cooler Purity % (Flags competitor products in branded coolers)  │
└────────────────────────────────────────────────────────────────────┘
```

## Key Engineering Highlights
* **Zero-Retraining SKU Catalog (`data/sku_catalog.json`):** Supports AB InBev brands (`Budweiser`, `Corona`, `San Miguel`, `Spaten`, `Franziskaner`, `Beck's`, `Hoegaarden`, `Stella Artois`) and competitors (`Heineken`, `Kingfisher`, `Carlsberg`, `Tuborg`, `Bira 91`). Adding a new SKU or festive pack takes seconds in JSON.
* **Pre-Inference Cost & Fraud Guardrails:** OpenCV blur/glare checks and Haversine GPS geofencing reject invalid uploads in `<35ms` before calling any VLM API.
* **Deterministic Commercial Math:** Gemini only extracts visual observations (`packs`, `units_per_pack`, `unit_volume_ml`, `visible_price`). Pure Python computes all `total_bottles`, `total_hl`, `SOS %`, and `Cooler Purity %` to eliminate arithmetic hallucinations.
* **Production API + Interactive Demo UI:** Exposed via **FastAPI** (`POST /audit-shelf`) for mobile/backend integration and **Streamlit** (`app.py`) for stakeholder demos.

## Quickstart

```bash
# 1. Configure environment
cp .env.example .env
# Add your free GEMINI_API_KEY from [https://aistudio.google.com](https://aistudio.google.com) to .env

# 2. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt

# 3. Run the automated benchmark & guardrail eval suite
python evals/run_vision_evals.py

# 4. Launch the FastAPI backend
uvicorn api.main:app --reload

# 5. Launch the Streamlit stakeholder demo dashboard
streamlit run app.py
```