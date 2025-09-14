import io, os, re, base64
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass
from PIL import Image
import numpy as np

# Optional OCR backends
from google.auth.exceptions import DefaultCredentialsError

# -------------------
# Utilities
# -------------------
KH_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

def normalize_digits_kh(s: str) -> str:
    return (s or "").translate(KH_DIGITS)

def to_py(x):
    import numpy as np
    if isinstance(x, dict):
        return {k: to_py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_py(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if hasattr(x, "tolist"):
        try: return x.tolist()
        except: pass
    return x

# -------------------
# Load image or PDF
# -------------------
def load_image_or_pdf(data: bytes, filename: str) -> Image.Image:
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        # render first page via pypdfium2
        import pypdfium2 as pdfium
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(data); tmp.flush()
            doc = pdfium.PdfDocument(tmp.name)
            page = doc[0]
            pil_img = page.render(scale=2).to_pil()
        try: os.unlink(tmp.name)
        except: pass
        return pil_img.convert("RGB")
    else:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        return im.convert("RGB")

# -------------------
# OCR backends
# -------------------
def ocr_lines_vision(img: Image.Image) -> List[str]:
    try:
        from google.cloud import vision
    except Exception:
        raise RuntimeError("google-cloud-vision not installed")
    try:
        client = vision.ImageAnnotatorClient()
    except DefaultCredentialsError as e:
        raise RuntimeError("Google ADC not found")
    except Exception as e:
        raise RuntimeError(f"Vision init error: {e}")
    import cv2
    rgb = np.array(img.convert("RGB"))
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encode failed")
    vimg = vision.Image(content=bytes(buf))
    resp = client.document_text_detection(image=vimg, image_context={"language_hints": ["en", "km"]})
    if resp.error.message:
        raise RuntimeError(f"Vision error: {resp.error.message}")
    lines: List[str] = []
    anno = resp.full_text_annotation
    if anno and anno.text:
        for t in anno.text.splitlines():
            t = t.strip()
            if t: lines.append(t)
    elif resp.text_annotations:
        full = (resp.text_annotations[0].description or "").splitlines()
        for t in full:
            t = t.strip()
            if t: lines.append(t)
    return lines

def ocr_lines_tesseract(img: Image.Image, lang: str = "eng") -> List[str]:
    try:
        import pytesseract
    except Exception:
        raise RuntimeError("pytesseract not installed")
    config = "--psm 6"
    try:
        txt = pytesseract.image_to_string(img, lang=lang, config=config)
    except Exception as e:
        raise RuntimeError(f"Tesseract error: {e}")
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    return lines

def ocr_lines_auto(img: Image.Image) -> Tuple[List[str], str]:
    # Prefer Vision; fallback to Tesseract
    try:
        lines = ocr_lines_vision(img)
        return lines, "vision"
    except Exception:
        pass
    try:
        lines = ocr_lines_tesseract(img, lang="eng")
        return lines, "tesseract"
    except Exception as e:
        return [], "none"

# -------------------
# Parsing helpers
# -------------------
AMT_RE = re.compile(r"(?<![\w])[-+]?\$?\s?[,.\d\u17e0-\u17e9\u17f0-\u17f9]+(?:[.,]\d{2})?(?![\w])")
CUR_HINTS = {"$":"USD", "USD":"USD", "៛":"KHR", "KHR":"KHR", "riel":"KHR", "khr":"KHR"}

DATE_PATTERNS = [
    r"\b(\d{4})[-/\.](\d{1,2})[-/\.](\d{1,2})\b",                 # YYYY-MM-DD
    r"\b(\d{1,2})[-/\.](\d{1,2})[-/\.](\d{2,4})\b",               # DD/MM/YYYY or MM/DD/YYYY
    r"\b(\d{1,2})\s+([A-Za-z]{3,})\s+(\d{4})\b",                  # 1 Aug 2024
]

H_TIME = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\b")

def _clean_amount_token(tok: str) -> Optional[float]:
    s = normalize_digits_kh(tok)
    s = s.replace(",", "")
    s = s.replace("៛", "")
    s = s.replace("$", "")
    s = s.strip()
    s = re.sub(r"[^\d\.\-]", "", s)
    if not s:
        return None
    try:
        return float(s)
    except:
        return None

def extract_amount(line: str) -> Optional[float]:
    # pick the last amount-like token
    cands = AMT_RE.findall(normalize_digits_kh(line))
    if not cands:
        return None
    for tok in reversed(cands):
        v = _clean_amount_token(tok)
        if v is not None:
            return v
    return None

def detect_currency(lines: List[str]) -> Optional[str]:
    joined = " ".join(lines)
    for k, v in CUR_HINTS.items():
        if k in joined:
            return v
    # fallback by symbol presence near totals
    if "$" in joined:
        return "USD"
    if "៛" in joined or "KHR" in joined:
        return "KHR"
    return None

def find_top_lines(lines: List[str], n: int = 6) -> List[str]:
    return lines[:min(len(lines), n)]

def guess_merchant_name(lines: List[str]) -> Optional[str]:
    tops = find_top_lines(lines, 5)
    noisy = ("invoice", "receipt", "tax", "vat", "tel", "phone", "email", "date", "no:", "no.", "ref", "customer")
    for l in tops:
        s = l.strip()
        if len(s) < 2: continue
        if sum(ch.isalpha() for ch in s) < 2: continue
        low = s.lower()
        if any(w in low for w in noisy): continue
        return s
    # fallback
    return tops[0] if tops else None

def extract_first(patterns: List[str], lines: List[str]) -> Optional[str]:
    for l in lines:
        t = normalize_digits_kh(l)
        for pat in patterns:
            m = re.search(pat, t, flags=re.I)
            if m:
                return m.group(0)
    return None

def extract_date(lines: List[str]) -> Optional[str]:
    for l in lines:
        t = normalize_digits_kh(l)
        for pat in DATE_PATTERNS:
            m = re.search(pat, t, flags=re.I)
            if m:
                # normalize to YYYY-MM-DD when possible
                try:
                    if len(m.groups()) == 3:
                        if "-" in pat or "/" in pat or "." in pat:
                            g = m.groups()
                            if len(g[0]) == 4:
                                y, mo, d = int(g[0]), int(g[1]), int(g[2])
                            else:
                                a, b, c = g
                                if len(c) == 2: c = "20"+c
                                # guess format by value
                                d1, m1 = int(a), int(b)
                                if d1 > 12:
                                    d, mo, y = d1, m1, int(c)
                                else:
                                    # ambiguous -> assume D/M/Y
                                    d, mo, y = d1, m1, int(c)
                            return f"{y:04d}-{mo:02d}-{d:02d}"
                        else:
                            # textual month
                            d, mon, y = m.groups()
                            import calendar
                            mo = list(calendar.month_abbr).index(mon[:3].title())
                            return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
                except:
                    return m.group(0)
    return None

def extract_time(lines: List[str]) -> Optional[str]:
    for l in lines:
        m = H_TIME.search(l)
        if m:
            hh, mm = int(m.group(1)), int(m.group(2))
            return f"{hh:02d}:{mm:02d}"
    return None

def extract_phone(lines: List[str]) -> Optional[str]:
    PHONE = re.compile(r"(?:\+?\d[\d\-\s]{6,}\d)")
    for l in lines[:12]:
        m = PHONE.search(l)
        if m: return m.group(0).strip()
    return None

def extract_email(lines: List[str]) -> Optional[str]:
    EMAIL = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+")
    for l in lines[:20]:
        m = EMAIL.search(l)
        if m: return m.group(0).strip()
    return None

def extract_address(lines: List[str]) -> Optional[str]:
    tops = lines[:15]
    KEYWORDS = ["st", "street", "road", "boulevard", "blvd", "sangkat", "khan", "phnom", "province",
                "ផ្លូវ", "សង្កាត់", "ខណ្ឌ", "ខេត្ត", "ភ្នំពេញ"]
    for l in tops:
        low = l.lower()
        if any(k in low for k in KEYWORDS):
            return l.strip()
    return None

def extract_ids(lines: List[str]) -> Dict[str, Optional[str]]:
    out = {"invoice_no": None, "receipt_no": None, "tax_id": None}
    for l in lines:
        t = l.lower()
        if out["invoice_no"] is None and ("invoice" in t):
            m = re.search(r"(?:invoice(?:\s*no\.?|\s*#|:)?\s*)([A-Za-z0-9\-/]+)", l, flags=re.I)
            if m: out["invoice_no"] = m.group(1).strip()
        if out["receipt_no"] is None and ("receipt" in t or "bill" in t):
            m = re.search(r"(?:receipt|bill)(?:\s*no\.?|\s*#|:)?\s*([A-Za-z0-9\-/]+)", l, flags=re.I)
            if m: out["receipt_no"] = m.group(1).strip()
        if out["tax_id"] is None and ("vat" in t or "tax" in t or "tin" in t):
            m = re.search(r"(?:VAT|TAX|TIN)[:\s\-]*([A-Za-z0-9\-]+)", l, flags=re.I)
            if m: out["tax_id"] = m.group(1).strip()
    return out

def extract_amounts(lines: List[str]) -> Dict[str, Optional[float]]:
    out = {"subtotal": None, "tax": None, "discount": None, "total": None}
    for l in lines:
        low = l.lower()
        if out["subtotal"] is None and "subtotal" in low:
            v = extract_amount(l);  out["subtotal"] = v
        if out["tax"] is None and ("tax" in low or "vat" in low):
            v = extract_amount(l);  out["tax"] = v
        if out["discount"] is None and "discount" in low:
            v = extract_amount(l);  out["discount"] = v
        # Prefer "grand total"/"amount due" over generic "total"
        if out["total"] is None and ("grand total" in low or "amount due" in low):
            v = extract_amount(l);  out["total"] = v
    # fallback: plain 'total' last occurrence
    if out["total"] is None:
        for l in reversed(lines):
            if "total" in l.lower():
                v = extract_amount(l)
                if v is not None:
                    out["total"] = v; break
    return out

def parse_items(lines: List[str]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    headers_idx = None
    HEADER_KEYS = ("item","description","qty","quantity","price","amount","total","unit")
    # find a header-ish line
    for i, l in enumerate(lines):
        low = l.lower()
        if sum(1 for k in HEADER_KEYS if k in low) >= 2:
            headers_idx = i; break
    if headers_idx is None:
        return items
    # collect until totals section
    for l in lines[headers_idx+1:]:
        low = l.lower()
        if any(k in low for k in ("subtotal","total","grand total","amount due","tax","vat","balance")):
            break
        # parse numbers in line
        nums = AMT_RE.findall(normalize_digits_kh(l))
        nums_clean = [_clean_amount_token(n) for n in nums if _clean_amount_token(n) is not None]
        if not nums_clean:
            # maybe it's continuation of description
            if items and len(items[-1]["description"]) < 100:
                items[-1]["description"] = (items[-1]["description"] + " " + l).strip()
            continue
        # heuristics:
        qty = None; unit_price = None; line_total = None
        if len(nums_clean) >= 3:
            qty, unit_price, line_total = nums_clean[0], nums_clean[-2], nums_clean[-1]
        elif len(nums_clean) == 2:
            unit_price, line_total = nums_clean[0], nums_clean[1]
        elif len(nums_clean) == 1:
            line_total = nums_clean[0]
        # description = remove the numbers from line
        desc = re.sub(AMT_RE, "", l).strip(" -\t")
        if desc or line_total is not None:
            items.append({
                "qty": qty,
                "description": desc,
                "unit_price": unit_price,
                "line_total": line_total
            })
    # cleanup: drop obviously bad entries
    cleaned = []
    for it in items:
        desc = re.sub(r"\s+", " ", (it["description"] or "")).strip()
        if not desc and it["line_total"] is None:
            continue
        it["description"] = desc
        cleaned.append(it)
    return cleaned

def parse_invoice_from_lines(lines: List[str]) -> Dict[str, Any]:
    lines = [l.strip() for l in lines if l and l.strip()]
    # core fields
    merchant_name = guess_merchant_name(lines)
    phone = extract_phone(lines)
    email = extract_email(lines)
    address = extract_address(lines)
    ids = extract_ids(lines)
    date = extract_date(lines)
    time = extract_time(lines)
    currency = detect_currency(lines)
    amounts = extract_amounts(lines)
    items = parse_items(lines)

    doc: Dict[str, Any] = {
        "doc_type": "invoice",
        "merchant": {
            "name": merchant_name,
            "phone": phone,
            "email": email,
            "address": address
        },
        "meta": {
            "invoice_no": ids.get("invoice_no"),
            "receipt_no": ids.get("receipt_no"),
            "tax_id": ids.get("tax_id"),
            "date": date,
            "time": time,
            "currency": currency
        },
        "amounts": amounts,
        "items": items,
        "raw_text_sample": lines[:30]
    }
    return doc
