from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import spacy
import re

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(title="Rental Agreement NER API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load spaCy model ───────────────────────────────────────────────────────────
# Run: python -m spacy download en_core_web_lg
try:
    nlp = spacy.load("en_core_web_lg")
except OSError:
    # Fallback to smaller model
    nlp = spacy.load("en_core_web_sm")

# ── Entity type mapping: spaCy label → our custom label ───────────────────────
LABEL_MAP = {
    "PERSON":   "PERSON",
    "ORG":      "ORG",
    "GPE":      "LOCATION",   # Geo-political entity (cities, states, countries)
    "LOC":      "LOCATION",   # Non-GPE locations
    "FAC":      "LOCATION",   # Facilities (buildings, addresses)
    "DATE":     "DATE",
    "TIME":     "DURATION",
    "MONEY":    "MONEY",
    "CARDINAL": None,          # Skip plain numbers
    "PERCENT":  "MONEY",
    "QUANTITY": "DURATION",
    "LAW":      "CLAUSE",
}

# ── Rental-specific rule-based patterns ───────────────────────────────────────
# These catch domain-specific terms spaCy might miss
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

def get_context(text: str, start: int, end: int, window: int = 40) -> str:
    """Extract surrounding context for an entity."""
    ctx_start = max(0, start - window)
    ctx_end   = min(len(text), end + window)
    snippet   = text[ctx_start:ctx_end].replace("\n", " ").strip()
    return snippet

def extract_rule_based(text: str, pattern_list: list, entity_type: str) -> list:
    """Apply regex patterns and return matched entities."""
    results = []
    for pattern in pattern_list:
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

def deduplicate(entities: list) -> list:
    """Remove overlapping entities, keeping the longest match."""
    entities = sorted(entities, key=lambda e: (e["start"], -(e["end"] - e["start"])))
    result = []
    last_end = -1
    for ent in entities:
        if ent["start"] >= last_end:
            result.append(ent)
            last_end = ent["end"]
    return result

def build_highlighted(text: str, entities: list) -> str:
    """Wrap entity spans with <ENTITY> tags in the original text."""
    sorted_ents = sorted(entities, key=lambda e: e["start"])
    result = []
    cursor = 0
    for ent in sorted_ents:
        if ent["start"] < cursor:
            continue
        result.append(text[cursor:ent["start"]])
        result.append(f'<ENTITY type="{ent["type"]}" text="{ent["text"]}">')
        result.append(text[ent["start"]:ent["end"]])
        result.append("</ENTITY>")
        cursor = ent["end"]
    result.append(text[cursor:])
    return "".join(result)


# ── Request / Response models ──────────────────────────────────────────────────
class NERRequest(BaseModel):
    text: str

class Entity(BaseModel):
    text:    str
    type:    str
    start:   int
    end:     int
    context: str
    source:  str   # "spacy" or "rule"

class NERResponse(BaseModel):
    entities:    list[Entity]
    highlighted: str
    total:       int


# ── Main endpoint ──────────────────────────────────────────────────────────────
@app.post("/ner", response_model=NERResponse)
def run_ner(req: NERRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    if len(text) > 100_000:
        raise HTTPException(status_code=400, detail="Text too long (max 100,000 chars).")

    entities = []

    # 1. spaCy model-based NER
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

    # 2. Rule-based patterns for rental-specific entities
    for pattern in CLAUSE_PATTERNS:
        entities.extend(extract_rule_based(text, [pattern], "CLAUSE"))
    for pattern in PROPERTY_PATTERNS:
        entities.extend(extract_rule_based(text, [pattern], "PROPERTY"))
    for pattern in DURATION_PATTERNS:
        entities.extend(extract_rule_based(text, [pattern], "DURATION"))

    # 3. Deduplicate overlapping spans
    entities = deduplicate(entities)

    # 4. Build highlighted text
    highlighted = build_highlighted(text, entities)

    return NERResponse(
        entities=entities,
        highlighted=highlighted,
        total=len(entities),
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": nlp.meta.get("name", "unknown")}
