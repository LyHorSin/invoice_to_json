from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from typing import Dict, Any, List, Optional
import io, os
from PIL import Image
import numpy as np

from core import load_image_or_pdf, ocr_lines_auto, parse_invoice_from_lines, to_py

app = FastAPI(title="Invoice/Receipt → JSON")

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/v1/invoice/parse")
async def parse_invoice(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload")
    try:
        img = load_image_or_pdf(data, file.filename)
    except Exception as e:
        raise HTTPException(status_code=415, detail=f"Cannot read image/pdf: {e}")

    lines, engine = ocr_lines_auto(img)
    if not lines:
        raise HTTPException(status_code=422, detail="OCR produced no text")
    doc = parse_invoice_from_lines(lines)
    doc["_debug_engine"] = engine
    return JSONResponse(to_py(doc))
