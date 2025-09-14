import argparse, json, sys, io, os
from typing import Optional
from PIL import Image

from core import load_image_or_pdf, ocr_lines_auto, ocr_lines_vision, ocr_lines_tesseract, parse_invoice_from_lines, to_py

def main():
    ap = argparse.ArgumentParser(description="Invoice/Receipt → JSON")
    ap.add_argument("--input", "-i", required=True, help="Path to invoice/receipt image or PDF")
    ap.add_argument("--output", "-o", required=True, help="Output JSON path")
    ap.add_argument("--engine", choices=["auto","vision","tesseract"], default="auto", help="OCR engine choice")
    ap.add_argument("--lang", default="eng", help="Tesseract languages, e.g., 'eng' or 'eng+khm'")
    ap.add_argument("--debug-lines", default=None, help="Optional path to save raw OCR lines")
    args = ap.parse_args()

    with open(args.input, "rb") as f:
        data = f.read()

    img = load_image_or_pdf(data, args.input)
    if args.engine == "vision":
        lines = ocr_lines_vision(img); engine = "vision"
    elif args.engine == "tesseract":
        lines = ocr_lines_tesseract(img, lang=args.lang); engine = "tesseract"
    else:
        lines, engine = ocr_lines_auto(img)

    if args.debug_lines:
        with open(args.debug_lines, "w", encoding="utf-8") as f:
            for L in lines: f.write(L+"\n")

    doc = parse_invoice_from_lines(lines)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(to_py(doc), f, ensure_ascii=False, indent=2)

    print(f"Saved JSON -> {args.output} (engine={engine})")

if __name__ == "__main__":
    main()
