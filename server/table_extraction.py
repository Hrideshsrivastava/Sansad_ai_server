import os, re, gc, logging, time, sys
import pdfplumber
import pandas as pd
from tqdm import tqdm
# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────
logging.basicConfig(
    filename="table_extraction.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

# ─────────────────────────────────────────────────────────────
# CID FIX (RESTORED FULL MAP)
# ─────────────────────────────────────────────────────────────
CID_MAP = {
    164: "में",   165: "े",    166: "र्टें", 167: "ें",
    170: "र्",   171: "ड़",   174: "श्र",   176: "त्त",
    177: "क्ष",  178: "ज्ञ",  179: "क्",   180: "ख्",
    181: "ग्",   184: "च्",   186: "ज्",   193: "ण्ड",
    194: "त्",   195: "वा",   197: "ध्",   198: "न्",
    200: "प्",   201: "ि",    202: "ण्",   203: "भ्य",
    204: "म्",   208: "ल्",   211: "व्",   212: "श्",
    213: "ष्",   214: "स्",   219: "न्",   224: "क्ष्म",
    229: "रि",   233: "ीं",   234: "र्",   236: "की",
    242: "ु",    243: "ूँ",   248: "क्र",  250: "ग्र",
    253: "त्र",  254: "द्र",  255: "प्र",  256: "फ्र",
    257: "ब्र",  258: "सी",   261: "स्र",  265: "क्त",
    280: "ोल्",  281: "ट्ठा", 292: "द्घा", 293: "द्द",
    294: "द्ध",  297: "द्भा", 299: "उ",    300: "द्व",
    302: "प्त",  306: "श्चि", 307: "श्न",  308: "श्ल",
    309: "श्व",  310: "ष्ट",  311: "ष्ठ",  313: "ह्न",
    314: "च",    315: "ह्य",  320: "दृ",   321: "रु",
    322: "रू",   323: "उ",    325: "घ्र",  328: "ध्र",
    332: "ों",   333: "ोर्",  334: "र्",   335: "ौं",
    367: "ट्र",  369: "ड्र",
}

_CID_RE = re.compile(r"\(cid:(\d+)\)")
_CIDSQ_RE = re.compile(r"\[\?(\d+)\]")

def fix_cid(text):
    if not text: return ""
    def _sub(m): return CID_MAP.get(int(m.group(1)), "")
    text = _CID_RE.sub(_sub, text)
    text = _CIDSQ_RE.sub(_sub, text)
    text = text.replace("\uf0b7", "•").replace("ककी", "की").replace("ममें", "में")
    return text.strip()

# ─────────────────────────────────────────────────────────────
# PAGE GATEKEEPER & EXTRACTION SETTINGS (RESTORED)
# ─────────────────────────────────────────────────────────────
_MIN_THIN_RECTS = 4
LINES_SETTINGS = {
    "vertical_strategy": "lines",
    "horizontal_strategy": "lines",
    "snap_tolerance": 4,
    "join_tolerance": 4,
    "edge_min_length": 10,
}

def count_thin_rects(page):
    return sum(1 for r in page.rects if (r["x1"] - r["x0"]) < 5 or (r["y1"] - r["y0"]) < 5)

# ─────────────────────────────────────────────────────────────
# HELPERS & VALIDATORS
# ─────────────────────────────────────────────────────────────
def clean_cell(cell):
    return fix_cid(str(cell).replace("\n", " ").strip()) if cell else ""

def is_real_table(raw):
    if not raw or len(raw) < 2: return False
    ncols = max(len(r) for r in raw)
    if ncols <= 1: return False
    total = sum(len(r) for r in raw)
    filled = sum(1 for r in raw for c in r if c and str(c).strip())
    
    # Check if it's just wrapped prose
    multi_cell_rows = sum(1 for row in raw if sum(1 for c in row if c and str(c).strip()) > 1)
    if multi_cell_rows == 0: return False
    
    return total > 0 and (filled / total) >= 0.25

_PAGE_NUM_RE = re.compile(r"^\d{1,4}(?:[-–,]\d{1,4})*$")
def is_toc(raw):
    if not raw or len(raw[0]) not in (2, 3): return False
    right = [str(r[-1]).strip() for r in raw if len(r) >= 2 and r[-1] and str(r[-1]).strip()]
    if len(right) < 3: return False
    page_like = sum(1 for v in right if _PAGE_NUM_RE.match(v))
    return (page_like / len(right)) > 0.6

# ─────────────────────────────────────────────────────────────
# CELL MERGE & REPAIR (RESTORED)
# ─────────────────────────────────────────────────────────────
def merge_split_headers(table):
    if not table: return table
    result, i = [], 0
    while i < len(table):
        row = [clean_cell(c) for c in table[i]]
        while i + 1 < len(table):
            nxt = [clean_cell(c) for c in table[i + 1]]
            empty_here = {j for j, c in enumerate(row) if not c}
            filled_nxt = {j for j, c in enumerate(nxt) if c}
            if filled_nxt and filled_nxt.issubset(empty_here):
                for j in filled_nxt: row[j] = nxt[j]
                i += 1
            else: break
        result.append(row)
        i += 1
    return result

def fill_merged_cells(table):
    if not table or len(table) < 2: return table
    ncols = max(len(r) for r in table)
    padded = [r + [""] * (ncols - len(r)) for r in table]
    result = [padded[0]]
    carry = [""] * ncols
    for row in padded[1:]:
        new_row = list(row)
        for col in range(min(3, ncols)): # Only carry downward for first 3 text cols
            if col < len(new_row):
                if new_row[col]: carry[col] = new_row[col]
                else: new_row[col] = carry[col]
        result.append(new_row)
    return result

# ─────────────────────────────────────────────────────────────
# CONTINUATION DETECTION
# ─────────────────────────────────────────────────────────────
_DATA_CELL_RE = re.compile(r"^[\d,.\-–\s]+$")
def is_continuation_table(raw, last_headers):
    if not raw or len(raw) < 2 or not last_headers: return False
    
    # Must match column count of previous table
    if len(raw[0]) != len(last_headers): return False

    def score(row):
        vals = [str(c).strip() for c in row if c and str(c).strip()]
        if not vals: return 0.0
        return sum(1 for v in vals if _DATA_CELL_RE.match(v) or len(v) < 25) / len(vals)

    return score(raw[0]) > 0.8 and score(raw[1]) > 0.8

# ─────────────────────────────────────────────────────────────
# NEW FIX: TARGETED TWO-TIER HEADER RESOLVER
# ─────────────────────────────────────────────────────────────
def resolve_two_tier_headers(raw):
    """Safely merges two-row headers (like Fatal -> Deaths) to stop 'unknown' columns."""
    if len(raw) < 2:
        return [clean_cell(c) for c in raw[0]], raw[1:]
        
    row0 = [clean_cell(c) for c in raw[0]]
    row1 = [clean_cell(c) for c in raw[1]]
    
    # Check if Row 1 is just numbers/data. If it is, it's NOT a sub-header.
    def is_pure_data(row):
        vals = [str(c).strip() for c in row if c and str(c).strip()]
        if not vals: return 0.0
        return sum(1 for v in vals if _DATA_CELL_RE.match(v)) / len(vals)
        
    if is_pure_data(row1) >= 0.5:
        return row0, raw[1:] # Row 1 is data, just return Row 0 as headers
        
    # It is a two-tier header! Forward-fill the parent categories.
    ff_row0 = list(row0)
    for i in range(1, len(ff_row0)):
        if not ff_row0[i] and ff_row0[i-1] and (i < len(row1) and row1[i]):
            ff_row0[i] = ff_row0[i-1]
            
    # Combine Row 0 and Row 1
    combined = []
    for i in range(len(ff_row0)):
        r0 = ff_row0[i]
        r1 = row1[i] if i < len(row1) else ""
        if r0 and r1 and r0 != r1:
            combined.append(f"{r0} - {r1}")
        elif r0:
            combined.append(r0)
        elif r1:
            combined.append(r1)
        else:
            combined.append("")
            
    return combined, raw[2:]

# ─────────────────────────────────────────────────────────────
# HEADER CLEANING
# ─────────────────────────────────────────────────────────────
def clean_headers(headers):
    out = []
    seen = {}
    for i, h in enumerate(headers):
        h = clean_cell(h)
        if not h or h.lower().startswith("col"):
            h = f"unknown_{i+1}"
        if h in seen:
            seen[h] += 1
            h = f"{h}_{seen[h]}"
        else:
            seen[h] = 0
        out.append(h)
    return out

# ─────────────────────────────────────────────────────────────
# RAW → DF
# ─────────────────────────────────────────────────────────────
def raw_to_df(raw, page_num, table_idx, last_headers):
    if not is_real_table(raw) or is_toc(raw):
        return None, last_headers

    # Repair table structure BEFORE reading headers
    cleaned = merge_split_headers(raw)
    cleaned = fill_merged_cells(cleaned)
    if len(cleaned) < 2: return None, last_headers

    is_cont = is_continuation_table(cleaned, last_headers)

    if is_cont:
        headers = last_headers
        data = cleaned
    else:
        # --> APPLIED FIX HERE: Safely pull raw_headers and sliced data
        raw_headers, data = resolve_two_tier_headers(cleaned)
        headers = clean_headers(raw_headers)
        
        # Reject bad headers
        if sum(1 for h in headers if h.startswith("unknown")) > (len(headers) / 2):
            logging.warning(f"Bad headers at page {page_num}, table {table_idx}")
            return None, last_headers
            
        last_headers = headers

    df = pd.DataFrame(
        [[clean_cell(c) for c in row] for row in data],
        columns=headers
    )
    
    # Drop completely empty rows
    df = df[df.apply(lambda r: any(str(v).strip() for v in r), axis=1)]
    if df.empty: return None, last_headers

    df.insert(0, "_page", page_num)
    df.insert(1, "_table", table_idx)
    df.insert(2, "_cont", int(is_cont))

    return df, last_headers

# ─────────────────────────────────────────────────────────────
# RAG FORMAT
# ─────────────────────────────────────────────────────────────
def df_to_rag(df, source):
    skip = {"_page", "_table", "_cont"}
    cols = [c for c in df.columns if c not in skip]
    
    # Final safety: reject if too many unknown columns
    if sum(1 for c in cols if c.startswith("unknown")) > (len(cols) / 2):
        return ""

    is_cont = bool(df["_cont"].iloc[0]) if "_cont" in df.columns else False
    prefix = " [continuation]" if is_cont else ""

    lines = []
    for _, row in df.iterrows():
        parts = [f"{col}: {row[col]}" for col in cols if str(row[col]).strip() and str(row[col]) != "nan"]
        if parts:
            lines.append(f"[{source} | पृष्ठ {row['_page']} | तालिका {row['_table']}{prefix}] " + " | ".join(parts))

    return "\n".join(lines)

# ─────────────────────────────────────────────────────────────
# MAIN EXTRACTION
# ─────────────────────────────────────────────────────────────
PDF_DIR = "debatepdf"
OUT_DIR = "output_tables"
os.makedirs(OUT_DIR, exist_ok=True)

pdfs = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]

for file in pdfs:
    print(f"\nProcessing: {file}")
    base = file.split(".")[0]
    rag_path = os.path.join(OUT_DIR, base + "_rag_table.txt")

    last_headers = []
    table_count = 0

    with open(rag_path, "w", encoding="utf-8") as rag_file:
        with pdfplumber.open(os.path.join(PDF_DIR, file)) as pdf:
            for p_num, page in enumerate(tqdm(pdf.pages, desc=f"Extracting {base}", unit="pg"), 1):
                
                # GATEKEEPER: Skip pages with no table grid lines
                if count_thin_rects(page) < _MIN_THIN_RECTS:
                    continue

                try:
                    # STRICT SETTINGS: Forces pdfplumber to use lines, not guess text gaps
                    tables = page.extract_tables(LINES_SETTINGS)

                    for t_idx, raw in enumerate(tables, 1):
                        df, last_headers = raw_to_df(raw, p_num, t_idx, last_headers)
                        
                        if df is not None:
                            table_count += 1
                            chunk = df_to_rag(df, base)
                            if chunk:
                                rag_file.write(chunk + "\n\n")
                        del df

                except Exception as e:
                    logging.error(f"{file} page {p_num}: {e}")

                if p_num % 20 == 0:
                    gc.collect()

    print(f"✅ Done. Found {table_count} tables.")