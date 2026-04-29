import spacy
import re
import json
from datetime import datetime
from pathlib import Path

# ── Local storage folder ───────────────────────────────────────────────────────
RESULTS_DIR = Path("ner_results")
RESULTS_DIR.mkdir(exist_ok=True)

# ── Load spaCy model ───────────────────────────────────────────────────────────
try:
    nlp = spacy.load("en_core_web_lg")
except OSError:
    nlp = spacy.load("en_core_web_sm")

# ── Entity type mapping ────────────────────────────────────────────────────────
LABEL_MAP = {
    "PERSON":   "PERSON",
    "ORG":      "ORG",
    "GPE":      "LOCATION",
    "LOC":      "LOCATION",
    "FAC":      "LOCATION",
    "DATE":     "DATE",
    "TIME":     "DURATION",
    "MONEY":    "MONEY",
    "CARDINAL": None,
    "PERCENT":  "MONEY",
    "QUANTITY": "DURATION",
    "LAW":      "CLAUSE",
}

# ── Rental-specific regex patterns ────────────────────────────────────────────
CLAUSE_PATTERNS = [
    r"\b(security deposit|late fee|grace period|termination clause|notice period|"
    r"early termination|renewal clause|rent escalation|subletting|subleasing|"
    r"maintenance clause|liability clause|pet deposit|utility clause)\b",
]
PROPERTY_PATTERNS = [
    r"\b(apartment|flat|studio|unit|suite|penthouse|townhouse|villa|bungalow|"
    r"duplex|premises|property|residence|dwelling)\b",
    r"\b(apt\.?|unit\s?#?\d+[a-zA-Z]?)\b",
]
DURATION_PATTERNS = [
    r"\b(\d+)\s*(day|days|week|weeks|month|months|year|years)\b",
    r"\b(one|two|three|six|twelve|twenty-four)\s*(month|months|year|years)\b",
]

# ── Helper functions ───────────────────────────────────────────────────────────
def get_context(text, start, end, window=40):
    ctx_start = max(0, start - window)
    ctx_end   = min(len(text), end + window)
    return text[ctx_start:ctx_end].replace("\n", " ").strip()

def extract_rule_based(text, patterns, entity_type):
    results = []
    for pattern in patterns:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            results.append({
                "text":    m.group(),
                "type":    entity_type,
                "start":   m.start(),
                "end":     m.end(),
                "context": get_context(text, m.start(), m.end()),
                "source":  "rule",
            })
    return results

def deduplicate(entities):
    entities = sorted(entities, key=lambda e: (e["start"], -(e["end"] - e["start"])))
    result, last_end = [], -1
    for ent in entities:
        if ent["start"] >= last_end:
            result.append(ent)
            last_end = ent["end"]
    return result

# ── Main NER function ──────────────────────────────────────────────────────────
def run_ner(text):
    entities = []

    # 1. spaCy ML-based NER
    doc = nlp(text)
    for ent in doc.ents:
        mapped = LABEL_MAP.get(ent.label_)
        if mapped is None:
            continue
        entities.append({
            "text":    ent.text,
            "type":    mapped,
            "start":   ent.start_char,
            "end":     ent.end_char,
            "context": get_context(text, ent.start_char, ent.end_char),
            "source":  "spacy",
        })

    # 2. Rule-based patterns
    entities.extend(extract_rule_based(text, CLAUSE_PATTERNS,   "CLAUSE"))
    entities.extend(extract_rule_based(text, PROPERTY_PATTERNS, "PROPERTY"))
    entities.extend(extract_rule_based(text, DURATION_PATTERNS, "DURATION"))

    # 3. Deduplicate overlapping spans
    entities = deduplicate(entities)

    return entities

# ── Save result to local JSON file ────────────────────────────────────────────
def save_result(text, entities):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath  = RESULTS_DIR / f"ner_{timestamp}.json"
    data = {
        "saved_at": datetime.now().isoformat(),
        "total":    len(entities),
        "text":     text,
        "entities": entities,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return filepath

# ── Print results to terminal ─────────────────────────────────────────────────
def print_results(entities):
    print(f"\n{'─'*60}")
    print(f"  Entities found: {len(entities)}")
    print(f"{'─'*60}")
    for e in entities:
        print(f"  [{e['type']:<10}]  {e['text']:<30}  ({e['source']})")
    print(f"{'─'*60}\n")

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Yahan apna rental agreement text paste karo
    text = """
    RESIDENTIAL LEASE AGREEMENT

    This Lease Agreement is made on January 1, 2025, by and between
    Greenfield Properties LLC ("Landlord"), located at 500 Main Street,
    Austin, TX 78701, and Sarah Mitchell and John Mitchell ("Tenants").

    PROPERTY: 1234 Elm Street, Apartment 4B, Austin, Texas 78702.

    LEASE TERM: February 1, 2025 to January 31, 2026 — twelve (12) months.

    RENT: Monthly rent is $2,450.00, due on the 1st. Late fee of $75.00
    applies after a 5-day grace period.

    SECURITY DEPOSIT: $2,450.00 held by Greenfield Properties LLC.

    TERMINATION: 60 days written notice required.

    Signed by: Robert Hayes, Property Manager, Greenfield Properties LLC.
    """

    print("Running NER...")
    entities  = run_ner(text)
    print_results(entities)

    saved_path = save_result(text, entities)
    print(f"Result saved to: {saved_path}")
