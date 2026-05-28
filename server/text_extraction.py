"""
Parliament PDF — Text Extraction v3
=====================================
Complete rewrite that fixes all issues found in v2:

FIXES:
  1. Split vowel marks in Hindi — 'करन े' → 'करने', 'अनमु ोदन' → 'अनुमोदन'
  2. Multi-line minister attributions (3-7 lines before colon) — joined correctly
  3. Numbered-question prefix (*191., 2075.) — now included in speaker detection
  4. Q&A chunking — one complete Question + Answer = one RAG chunk
  5. Garbage pages (partial table extractions) — filtered out reliably
  6. Hindi minister attributions — detected alongside English ones

OUTPUT per PDF:
  output_text/<name>.txt        — clean plain text, page-separated
  output_text/<name>_rag.txt    — best for RAG: Q+A pairs + oral debate turns
  output_text/<name>_pages.txt  — one chunk per page (keyword search fallback)

Run:
  pip install pdfplumber --break-system-packages
  python text_extraction_v3.py
"""

import os, re, gc, logging, time, sys
import pdfplumber

# ── Logging ───────────────────────────────────────────────────────
logging.basicConfig(
    filename="text_extraction_v3.log",
    level=logging.WARNING,
    format="%(asctime)s  %(message)s",
)

# ─────────────────────────────────────────────────────────────────
# 1. CID REPAIR MAP
# ─────────────────────────────────────────────────────────────────
CID_MAP = {
    165:"े",   167:"ें",  164:"में",  233:"ीं",  242:"ु",   243:"ूँ",  201:"ि",   335:"ौं",
    170:"र्",  179:"क्",  181:"ग्",   184:"च्",  186:"ज्",  194:"त्",  197:"ध्",  198:"न्",
    200:"प्",  202:"ण्",  204:"म्",   211:"व्",  212:"श्",  213:"ष्",  214:"स्",  219:"न्",
    234:"र्",  258:"सी",  306:"श्चि", 322:"रू",  334:"र्",
    171:"ड़",  174:"श्र", 176:"त्त",  177:"क्ष", 178:"ज्ञ", 180:"ख्",  193:"ण्ड", 195:"वा",
    203:"भ्य", 208:"ल्",  224:"क्ष्म",229:"रि",  236:"की",  248:"क्र", 250:"ग्र", 253:"त्र",
    254:"द्र", 255:"प्र", 256:"फ्र",  257:"ब्र", 261:"स्र", 265:"क्त", 280:"ोल्",281:"ट्ठा",
    292:"द्घा",293:"द्द", 294:"द्ध",  297:"द्भा",299:"उ",   300:"द्व", 302:"प्त", 307:"श्न",
    308:"श्ल", 309:"श्व", 310:"ष्ट",  311:"ष्ठ", 313:"ह्न", 314:"च",   315:"ह्य", 320:"दृ",
    321:"रु",  323:"उ",   325:"घ्र",  328:"ध्र", 332:"ों",  333:"ोर्", 367:"ट्र", 369:"ड्र",
    166:"र्टें",
}

def fix_cid(text: str) -> str:
    if not text:
        return ""
    def _r(m):
        cid = int(m.group(1))
        if cid not in CID_MAP:
            logging.warning(f"Unknown CID: {cid}")
        return CID_MAP.get(cid, f"[?{cid}]")
    text = re.sub(r"\(cid:(\d+)\)", _r, text)
    text = re.sub(r"\[\?(\d+)\]",   _r, text)
    text = text.replace("\uf02a", "*")
    text = text.replace("ककी", "की").replace("ममें", "में")
    return text


# ─────────────────────────────────────────────────────────────────
# 2. HINDI VOWEL-SPLIT REPAIR
# ─────────────────────────────────────────────────────────────────
def fix_hindi_vowel_splits(text: str) -> str:
    text = re.sub(
        r"([\u0900-\u097F])\s+([\u093E-\u094F\u0902\u0903\u093A\u093B])",
        r"\1\2", text
    )
    text = re.sub(
        r"([\u0915-\u0939])([\u093E-\u094F])\s+([\u0915-\u0939])",
        r"\1\2\3", text
    )
    return text


# ─────────────────────────────────────────────────────────────────
# 3. NOISE LINE DETECTION
# ─────────────────────────────────────────────────────────────────
_NOISE_RE = [
    re.compile(r"^12\.\d{2}\.\d{4}\s+\d{1,4}\s*$"),   # "12.03.2025   66"
    re.compile(r"^\d{1,4}\s*$"),                        # lone page number
    re.compile(r"^[_\-\s─]+$"),                         # separator lines
    re.compile(r"^\*{1,3}\s*\d{1,4}\s*$"),              # "*181" alone
    re.compile(r"^_{2,}$"),
    re.compile(r"^[A-Z]\s*$"),                          # lone letters from table remnants
    re.compile(r"^\([a-z]\s*$"),                        # "(a" orphan — table artifact
]

def is_noise_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    for pat in _NOISE_RE:
        if pat.match(s):
            return True
    return False

def is_garbage_page(text: str) -> bool:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return True
    avg = sum(len(l) for l in lines) / len(lines)
    if avg < 8:
        return True
    real = [l for l in lines if len(l) > 10]
    return len(real) < 3

_TOC_LINE_RE = re.compile(r".{10,}\s+\d{1,4}\s*$")

def is_toc_page(text: str) -> bool:
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 5:
        return True
    hits = sum(1 for l in lines if _TOC_LINE_RE.search(l))
    return (hits / len(lines)) > 0.4


# ─────────────────────────────────────────────────────────────────
# 4. TABLE MASKING
# ─────────────────────────────────────────────────────────────────
def get_table_bboxes(page) -> list:
    bboxes = []
    try:
        if len(page.rects) > 10:
            f = page.debug_tablefinder({
                "vertical_strategy":   "lines",
                "horizontal_strategy": "lines",
                "snap_tolerance": 4,
                "join_tolerance": 4,
                "edge_min_length": 10,
            })
            bboxes = [t.bbox for t in f.tables]
        if not bboxes:
            f = page.debug_tablefinder({
                "vertical_strategy":   "text",
                "horizontal_strategy": "text",
                "snap_tolerance": 5,
                "join_tolerance": 5,
            })
            bboxes = [t.bbox for t in f.tables]
    except Exception:
        pass
    return bboxes

def mask_tables(page):
    bboxes = get_table_bboxes(page)
    if not bboxes:
        return page
    return page.filter(
        lambda obj: obj["object_type"] == "char"
        and not any(
            b[0] <= obj["x0"] <= b[2] and b[1] <= obj["top"] <= b[3]
            for b in bboxes
        )
    )


# ─────────────────────────────────────────────────────────────────
# 5. PAGE TEXT CLEANING
# ─────────────────────────────────────────────────────────────────
def clean_page_text(raw: str) -> str:
    if not raw:
        return ""
    raw = fix_cid(raw)
    raw = fix_hindi_vowel_splits(raw)
    lines = raw.splitlines()
    lines = [l for l in lines if not is_noise_line(l)]

    merged = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.endswith("-") and i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if nxt and nxt[0].islower():
                merged.append(line[:-1] + nxt)
                i += 2
                continue
        merged.append(line)
        i += 1

    cleaned = [l.strip() for l in merged if l.strip()]
    return "\n".join(cleaned)


# ─────────────────────────────────────────────────────────────────
# 6. MINISTER NAME NORMALISATION
# ─────────────────────────────────────────────────────────────────
def normalize_minister_names(text: str) -> str:
    lines = text.split("\n")
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]

        # English-only start condition based on instruction
        is_minister_start = (
            re.match(r"^THE MINISTER", line)
            or re.match(r"^MINISTER OF STATE", line)
        )

        if is_minister_start and not line.rstrip().endswith(":"):
            block = [line]
            j = i + 1
            while j < len(lines) and j < i + 10:
                block.append(lines[j])
                if lines[j].rstrip().endswith(":"):
                    break
                j += 1
            joined = " ".join(b.strip() for b in block)
            out.append(joined)
            i = j + 1
        else:
            out.append(line)
            i += 1

    return "\n".join(out)


# ─────────────────────────────────────────────────────────────────
# 7. SPEAKER / Q&A DETECTION
# ─────────────────────────────────────────────────────────────────
SPEAKER_RE = re.compile(
    r"^("
    # ── Numbered questions (starred and unstarred, English and Hindi) ──
    r"\*?\d{3,4}\.\s*"
    r"(?:(?:SHRI|SHRIMATI|DR\.|MR\.|SMT\.|सुश्री)\s+[A-Z\u0900-\u097F][A-Z\u0900-\u097F\s\.\(\)]{2,60}?"
    r"|(?:श्री|श्रीमती|डॉ\.)\s+[\u0900-\u097F][^\n:]{3,60}?)"
    # ── Oral debate — English speakers ──
    r"|(?:SHRI|SHRIMATI|DR\.|MR\.|SMT\.)\s+[A-Z][A-Z\s\.\(\)]{2,60}?"
    # ── Oral debate — Hindi speakers ──
    r"|(?:माननीय\s+)?(?:अध्यक्ष|उपाध्यक्ष|मंत्री\s+महोदय)[^\:]{0,40}?"
    r"|(?:श्री|श्रीमती|डॉ\.|सुश्री)\s+[\u0900-\u097F][^\n:]{3,60}?"
    # ── Minister answers (English, after normalization) — 400 chars, greedy ──
    r"|(?:THE\s+)?(?:MINISTER|SPEAKER|CHAIRMAN|DEPUTY\s+SPEAKER|PRIME\s+MINISTER)[^\n:]{0,400}"
    # ── Minister answers (Hindi, after normalization) ──
    r"|(?:संसदीय\s+कार्य\s+मंत्री|संसदीय\s+कायर्\s+मत्रं ी)[^\:]{0,80}?"
    r"|(?:रेल\s*मत्रं ी|रेल\s*मंत्री|कोयला\s*मत्रं ी|उपभोक्ता[^\:]{0,60}?)"
    r"[^\:]{0,60}?"
    r")\s*:",
    re.MULTILINE,
)

COSIGNATORY_RE = re.compile(
    r"^(?:SHRI|SHRIMATI|DR\.|MR\.|SMT\.|श्री|श्रीमती|डॉ\.|सुश्री)\s+"
    r"[A-Z\u0900-\u097F][A-Z\u0900-\u097F\s\.\(\)]{2,60}?:\s*$",
    re.MULTILINE,
)

def split_into_turns(text: str, source: str, start_page: int, end_page: int) -> list:
    matches = list(SPEAKER_RE.finditer(text))

    if not matches:
        cleaned = text.strip()
        if not cleaned:
            return []
        return [{
            "speaker": "PROCEEDINGS",
            "text":    cleaned,
            "source":  source,
            "pages":   _page_range(start_page, end_page),
            "type":    "proceedings",
        }]

    turns = []
    for idx, match in enumerate(matches):
        raw_speaker = match.group(1).strip()
        text_start  = match.end()
        text_end    = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body        = text[text_start:text_end].strip()

        if not body:
            continue

        chunk_type = _classify_turn(raw_speaker, body)

        body = re.sub(r"…?\s*\(व्यवधान\)", " [interruption]", body)
        body = re.sub(r"\.\.\.?\s*\(interruption\)", " [interruption]", body, flags=re.IGNORECASE)
        body = re.sub(r"\s+", " ", body).strip()

        if len(body) < 25:
            continue

        speaker = re.sub(r"^\*?\d{3,4}\.\s*", "", raw_speaker).strip()

        turns.append({
            "speaker": speaker,
            "text":    body,
            "source":  source,
            "pages":   _page_range(start_page, end_page),
            "type":    chunk_type,
        })

    return turns

def _classify_turn(speaker: str, body: str) -> str:
    if re.match(r"\*?\d{3,4}\.", speaker):
        q_num = int(re.search(r"\d{3,4}", speaker).group())
        if q_num < 1000:
            return "starred_question"
        return "unstarred_question"
    if re.search(r"MINISTER|मत्रं ी|मंत्री", speaker):
        return "minister_answer"
    if re.search(r"SPEAKER|अध्यक्ष|CHAIRMAN", speaker):
        return "chair"
    return "oral_debate"

def _page_range(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}-{end}"


# ─────────────────────────────────────────────────────────────────
# 8. Q+A STITCHING
# ─────────────────────────────────────────────────────────────────
def stitch_qa_pairs(turns: list) -> list:
    result  = []
    skip    = set()

    for i, turn in enumerate(turns):
        if i in skip:
            continue

        if turn["type"] in ("starred_question", "unstarred_question"):
            answer_idx = None
            for j in range(i + 1, min(i + 6, len(turns))):
                if turns[j]["type"] == "minister_answer":
                    answer_idx = j
                    break
                if turns[j]["type"] in ("starred_question", "unstarred_question"):
                    break 

            if answer_idx is not None:
                q    = turn
                ans  = turns[answer_idx]
                context_turns = [
                    turns[k] for k in range(i + 1, answer_idx)
                    if turns[k]["type"] not in ("starred_question", "unstarred_question")
                ]
                context_text = " ".join(t["text"] for t in context_turns).strip()

                combined_text = f"QUESTION ({q['speaker']}): {q['text']}"
                if context_text:
                    combined_text += f"\n\n{context_text}"
                combined_text += f"\n\nMINISTER ({ans['speaker']}): {ans['text']}"

                q_pages   = q["pages"].split("-")
                ans_pages = ans["pages"].split("-")
                all_pages = [int(p) for p in q_pages + ans_pages]
                merged_pages = _page_range(min(all_pages), max(all_pages))

                result.append({
                    "speaker": f"{q['speaker']} + {ans['speaker']}",
                    "text":    combined_text,
                    "source":  q["source"],
                    "pages":   merged_pages,
                    "type":    "qa_pair",
                })

                skip.add(answer_idx)
                for k in range(i + 1, answer_idx):
                    skip.add(k)
                continue

        result.append(turn)

    return result


# ─────────────────────────────────────────────────────────────────
# 9. RAG SERIALISATION
# ─────────────────────────────────────────────────────────────────
def turn_to_rag(turn: dict) -> str:
    type_label = {
        "qa_pair":           "Q+A",
        "starred_question":  "प्रश्न",
        "unstarred_question":"प्रश्न",
        "minister_answer":   "उत्तर",
        "oral_debate":       "वाद-विवाद",
        "chair":             "अध्यक्ष",
        "proceedings":       "कार्यवाही",
    }.get(turn["type"], turn["type"])

    header = (
        f"[{turn['source']} | पृष्ठ {turn['pages']} "
        f"| {type_label} | {turn['speaker']}]"
    )
    return f"{header}\n{turn['text']}"

def page_to_rag(text: str, source: str, page_num: int) -> str:
    return f"[{source} | पृष्ठ {page_num}]\n{text}"

def _flush_pending(text: str, source: str, start: int, end: int, out: list):
    turns = split_into_turns(text, source, start, end)
    out.extend(turns)

# ─────────────────────────────────────────────────────────────────
# 10. MAIN LOOP
# ─────────────────────────────────────────────────────────────────
def pr(msg, end="\n"):
    print(msg, end=end, flush=True)


PDF_DIR = "debatepdf"
OUT_DIR = "output_text"
os.makedirs(OUT_DIR, exist_ok=True)

pdf_files = sorted(f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf"))
pr(f"Found {len(pdf_files)} PDFs  →  '{OUT_DIR}/'")

for file_idx, filename in enumerate(pdf_files, 1):
    pdf_path  = os.path.join(PDF_DIR, filename)
    base      = filename.replace(".pdf", "")
    txt_out   = os.path.join(OUT_DIR, f"{base}.txt")
    rag_out   = os.path.join(OUT_DIR, f"{base}_rag.txt")
    pages_out = os.path.join(OUT_DIR, f"{base}_pages.txt")

    if os.path.exists(rag_out):
        pr(f"[{file_idx}/{len(pdf_files)}] SKIP  {filename}")
        continue

    pr(f"\n[{file_idx}/{len(pdf_files)}] {filename}")
    t0 = time.time()

    plain_pages  = []
    page_chunks  = []
    all_turns    = []

    pending_text  = ""
    pending_start = 1

    try:
        with pdfplumber.open(pdf_path) as pdf:
            total = len(pdf.pages)
            pr(f"  {total} pages")

            for page_num, page in enumerate(pdf.pages, 1):
                if page_num == 1 or page_num % 50 == 0 or page_num == total:
                    el   = time.time() - t0
                    rate = page_num / el if el > 0 else 0
                    eta  = (total - page_num) / rate if rate > 0 else 0
                    pr(
                        f"  pg {page_num:4d}/{total}"
                        f"  {rate:.1f} pg/s"
                        f"  ETA {eta/60:.1f}m"
                        f"  turns: {len(all_turns)}   ",
                        end="\r",
                    )

                try:
                    clean_page = mask_tables(page)
                    raw = clean_page.extract_text(x_tolerance=3, y_tolerance=3) or ""
                    page_text = clean_page_text(raw)

                    if not page_text or is_toc_page(page_text) or is_garbage_page(page_text):
                        if pending_text.strip():
                            _flush_pending(
                                pending_text, base, pending_start,
                                page_num - 1, all_turns
                            )
                            pending_text  = ""
                            pending_start = page_num + 1
                        continue

                    plain_pages.append((page_num, page_text))
                    page_chunks.append((page_num, page_text))

                    pending_text += "\n" + page_text

                    if page_num % 5 == 0 and pending_text.strip():
                        matches = list(SPEAKER_RE.finditer(pending_text))
                        if len(matches) >= 2:
                            flush_end  = matches[-1].start()
                            flush_text = normalize_minister_names(pending_text[:flush_end])
                            _flush_pending(
                                flush_text, base, pending_start,
                                page_num, all_turns
                            )
                            pending_text  = pending_text[flush_end:]
                            pending_start = page_num

                except Exception as e:
                    logging.error(f"{filename} p{page_num}: {e}")
                finally:
                    gc.collect()

            if pending_text.strip():
                flush_text = normalize_minister_names(pending_text)
                _flush_pending(flush_text, base, pending_start, total, all_turns)

        pr("")

        if not plain_pages:
            pr("  No text extracted.")
            continue

        stitched_turns = stitch_qa_pairs(all_turns)
        el = time.time() - t0

        with open(txt_out, "w", encoding="utf-8") as f:
            for page_num, text in plain_pages:
                f.write(f"\n{'─'*60}\nPAGE {page_num}\n{'─'*60}\n\n{text}\n")

        with open(rag_out, "w", encoding="utf-8") as f:
            for turn in stitched_turns:
                if len(turn["text"]) < 30:
                    continue
                f.write(turn_to_rag(turn) + "\n\n")

        with open(pages_out, "w", encoding="utf-8") as f:
            for page_num, text in page_chunks:
                f.write(page_to_rag(text, base, page_num) + "\n\n")

        type_counts = {}
        for t in stitched_turns:
            type_counts[t["type"]] = type_counts.get(t["type"], 0) + 1
        unique_sp = len(set(t["speaker"] for t in stitched_turns if t["type"] != "proceedings"))
        pr(f"  ✓ {len(plain_pages)} pages  |  {len(stitched_turns)} chunks  |  {unique_sp} speakers")
        pr(f"  ✓ types: {type_counts}")
        pr(f"  ✓ {el/60:.1f} min")
        pr(f"  ✓ RAG (Q+A turns) → {rag_out}")
        pr(f"  ✓ RAG (pages)     → {pages_out}")
        pr(f"  ✓ Plain text      → {txt_out}")

    except KeyboardInterrupt:
        pr(f"\n  Stopped. Writing {len(all_turns)} turns collected so far.")
        stitched = stitch_qa_pairs(all_turns)
        with open(rag_out, "w", encoding="utf-8") as f:
            for turn in stitched:
                if len(turn["text"]) >= 30:
                    f.write(turn_to_rag(turn) + "\n\n")
        sys.exit(0)

    except Exception as e:
        logging.error(f"Failed: {filename}: {e}")
        pr(f"  ✗ {e}")

pr("\nAll done.")

