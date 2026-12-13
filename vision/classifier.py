import json
import os
import time
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

load_dotenv()

class BrandItemObservation(BaseModel):
    brand: str = Field(description="Brand name (e.g., Budweiser, Corona, San Miguel, Spaten, Heineken, Berg).")
    sku_name: str = Field(description="Specific SKU or pack name if visible (e.g., Corona Extra 6-Pack, Budweiser 330ml).")
    ownership: Literal["AB_INBEV", "COMPETITOR", "NON_BEER"] = Field(
        description="AB_INBEV if in AB InBev catalog, COMPETITOR for rival beer brands, NON_BEER for soda/water/energy."
    )
    unit_type: Literal["SINGLE_BOTTLE_OR_CAN", "MULTI_PACK_CARTON", "CRATE_OR_CASE"]
    count: int = Field(description="Exact visible count of units/packs/crates of this SKU.")
    shelf_zone: Literal["TOP_SHELF", "EYE_LEVEL", "BOTTOM_SHELF", "FLOOR_STACK"]

class VisionAuditRaw(BaseModel):
    asset_type: Literal["AMBIENT_SHELF", "BRANDED_COOLER", "MULTI_BRAND_COOLER", "FLOOR_DISPLAY"]
    branded_asset_owner: str = Field(
        description="Who owns the branded cooler or display header (e.g., 'AB InBev - Budweiser', 'AB InBev - Corona', 'None')."
    )
    items: list[BrandItemObservation]
    posm_detected: list[str] = Field(
        description="Branded POSM elements visible (e.g., 'NFL Header Card', 'NFL Floor Mat', 'Corona Banner')."
    )
    visible_prices: list[str] = Field(
        description="Any visible price tags read via OCR (e.g., '€6.29', '€8.49', '€6.99')."
    )
    out_of_stock_gaps: int = Field(description="Number of visible empty shelf/cooler gaps where stock is missing.")
    executive_notes: str = Field(description="1-2 sentence audit summary of execution quality and competitor presence.")

def classify_retail_asset(
    original_image_path: str,
    annotated_image_path: str | None = None,
    yolo_facings_count: int = 0,
) -> tuple[VisionAuditRaw, float]:
    """
    Stage 2: Adaptive Zero-Shot VLM Classifier.
    Uses annotated Set-of-Mark image when YOLO grounded >=3 bottles,
    otherwise uses clean original image for cardboard 6-packs/crates/displays.
    """
    start = time.perf_counter()

    with open("data/sku_catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)

    abi_brands = [b["brand"] for b in catalog["own_brands"]]
    comp_brands = [b["brand"] for b in catalog["competitor_brands"]]

    # Adaptive routing: use SoM annotated image only if YOLO found enough exposed bottles
    use_annotated = annotated_image_path and os.path.exists(annotated_image_path) and yolo_facings_count >= 3
    target_path = annotated_image_path if use_annotated else original_image_path
    img = Image.open(target_path)

    prompt = f"""You are an enterprise Retail Execution Vision Auditor for AB InBev.
Analyze this retail store photo and return a structured audit.

AB InBev Owned Brands (ownership = AB_INBEV): {', '.join(abi_brands)}
(Note: 'Anheuser-Busch Bud' = Budweiser; 'San Miguel', 'Spaten', 'Franziskaner', 'Corona', 'Beck's' are ALL AB_INBEV.)
Known Competitor Beer Brands (ownership = COMPETITOR): {', '.join(comp_brands)} (plus any other rival beer brand like Warsteiner, Duckstein, etc.)
Non-beer items like Coca-Cola, Pepsi, Fanta, Water, Energy Drinks = NON_BEER.

Instructions:
1. Identify the primary asset_type (AMBIENT_SHELF, BRANDED_COOLER, MULTI_BRAND_COOLER, or FLOOR_DISPLAY).
2. Identify every visible beer brand/SKU, its ownership, unit_type, and accurate visible count.
3. For branded coolers, check carefully if ANY competitor or non-beer product is inside an AB InBev cooler.
4. List all visible POSM (headers, floor mats, banners) and OCR any visible price tags.
5. Count any obvious out-of-stock empty gaps."""

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[img, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=VisionAuditRaw,
            temperature=0.0,
        ),
    )

    audit = VisionAuditRaw.model_validate_json(response.text)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return audit, latency_ms