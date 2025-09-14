# Invoice / Receipt → JSON (Python)

Fast, practical invoice/receipt parser with **OCR → field extraction**. Works best with **Google Cloud Vision**; falls back to **Tesseract** if Vision credentials are not available.

- CLI: `python invoice2json.py --input invoice.jpg --output out.json`
- API: FastAPI service `POST /v1/invoice/parse`

> Tip: For the most accurate OCR (multi‑language including Khmer), export Vision credentials:  
> `export GOOGLE_APPLICATION_CREDENTIALS="/absolute/path/to/vision.json"`

## Install
```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## CLI usage
```bash
python invoice2json.py --input /path/to/invoice_or_receipt.(jpg|png|pdf) --output out.json
# Options:
#   --engine auto|vision|tesseract   (default auto)
#   --lang eng                        (tesseract langs; default 'eng')
#   --debug-lines lines.txt           (write raw OCR lines)
```

## API usage
```bash
uvicorn app:app --reload --port 8000

curl -s -X POST "http://127.0.0.1:8000/v1/invoice/parse"   -F 'file=@"/path/to/invoice.pdf";type=application/pdf' | jq
```

## Output JSON (example)
```json
{
  "doc_type": "invoice",
  "merchant": {
    "name": "Coffee House",
    "phone": "+855 12 345 678",
    "email": "hello@coffee.kh",
    "address": "No.123, St. 51, Phnom Penh"
  },
  "meta": {
    "invoice_no": "INV-2024-0012",
    "receipt_no": null,
    "date": "2024-08-01",
    "time": "14:36",
    "currency": "USD"
  },
  "amounts": {
    "subtotal": 5.0,
    "tax": 0.5,
    "discount": 0.0,
    "total": 5.5
  },
  "items": [
    {"qty": 1, "description": "Latte", "unit_price": 3.5, "line_total": 3.5},
    {"qty": 1, "description": "Croissant", "unit_price": 2.0, "line_total": 2.0}
  ],
  "raw_text_sample": ["Coffee House", "Receipt No: 12345", "..."]
}
```

### Notes
- PDF support: first page is rendered via **pypdfium2**.
- Tesseract fallback requires Tesseract installed on your system. For Khmer OCR with Tesseract, you must install `khm` traineddata and set `TESSDATA_PREFIX` accordingly. Vision is recommended.
