import re


# Negation-cue patterns: detect phrases that exclude a category.
_NEGATION_PATTERNS = [
    r"\bnot\s+for\s+([^,.;]+?)(?=,|\.|;|\bbut\b|\bonly\b|$)",
    r"\bno\s+([^,.;]+?)(?=,|\.|;|\bbut\b|\bonly\b|$)",
    r"\bexcept\s+(?:for\s+)?([^,.;]+?)(?=,|\.|;|\bbut\b|\bonly\b|$)",
    r"\bexcluding\s+([^,.;]+?)(?=,|\.|;|\bbut\b|\bonly\b|$)",
    r"\bother\s+than\s+([^,.;]+?)(?=,|\.|;|\bbut\b|\bonly\b|$)",
]


def _negated_text(text):
    """Extract text that appears after negation cues."""
    spans = []
    for pattern in _NEGATION_PATTERNS:
        spans.extend(m.group(1) for m in re.finditer(pattern, text))
    return " ".join(spans)


def _term_in_text(term, text):
    """Word-boundary match with trailing-s tolerance."""
    return bool(re.search(r"\b" + re.escape(term) + r"s?\b", text))


def extract_profile(text):
    """Extract beneficiary profile from natural-language text.

    Returns a dict with keys like "student", "farmer", "caste", etc.
    Only explicitly detected attributes are included (unknown = absent, not False).
    Negation awareness prevents false positives from phrases like
    "not for students, only for farmers".
    """
    text_lower = text.lower()
    negated = _negated_text(text_lower)

    profile = {}

    # Widow
    if _term_in_text("widow", text_lower) and "widow" not in negated:
        profile["widow"] = True

    # Ex-serviceman
    if (_term_in_text("ex-serviceman", text_lower) or
            _term_in_text("ex serviceman", text_lower)):
        if "ex-serviceman" not in negated and "ex serviceman" not in negated:
            profile["ex_serviceman"] = True

    # Student (broad detection)
    student_terms = ["student", "studying", "study", "college", "university",
                     "pursuing", "undergraduate", "postgraduate", "scholar",
                     "learner"]
    if (any(_term_in_text(t, text_lower) for t in student_terms)
            and "student" not in negated):
        profile["student"] = True

    # Farmer (occupation context, NOT academic subject)
    farmer_terms = ["farmer", "farming", "cultivator", "agriculturist",
                    "kisan", "krishak", "farm owner", "farm labourer",
                    "farm laborer"]
    occupation_phrases = ["i am a", "i'm a", "as a", "being a", "i work as"]
    text_has_farmer = any(_term_in_text(t, text_lower) for t in farmer_terms)
    text_has_occupation = any(phrase in text_lower
                             for phrase in occupation_phrases)
    academic_terms = ["studies", "study", "course", "degree", "education"]
    text_has_academic = any(_term_in_text(t, text_lower)
                           for t in academic_terms)
    if text_has_farmer and "farmer" not in negated:
        if text_has_occupation or not text_has_academic:
            profile["farmer"] = True

    # Senior citizen
    senior_terms = ["senior citizen", "elderly", "old age", "retired",
                    "retiree", "pensioner"]
    if (any(_term_in_text(t, text_lower) for t in senior_terms)
            and "senior_citizen" not in negated):
        profile["senior_citizen"] = True

    # Disability
    disability_terms = ["disabled", "disability", "person with disability",
                        "person with disabilities", "pwd", "divyang", "divyangjan",
                        "differently abled", "physically challenged"]
    if (any(_term_in_text(t, text_lower) for t in disability_terms)
            and "disabled" not in negated):
        profile["disabled"] = True

    # Woman
    woman_terms = ["woman", "women", "female", "girl", "mother",
                   "daughter", "wife", "lady", "mahila"]
    if (any(_term_in_text(t, text_lower) for t in woman_terms)
            and "women" not in negated):
        profile["women"] = True

    # SC/ST caste detection (word-boundary match)
    words = re.findall(r"\b\w+\b", text_lower)
    negated_words = set(re.findall(r"\b\w+\b", negated))
    if "sc" in words and "sc" not in negated_words:
        profile["caste"] = "SC"
    if "st" in words and "st" not in negated_words:
        profile["caste"] = "ST"

    return profile


def check_eligibility(profile, scheme):
    """Return True if the user profile matches the scheme eligibility rules.

    Requirements enforced:
    - Skip schemes with empty eligibility_metadata.
    - Every non-null field in eligibility_metadata must match the user's profile.
      If any required field mismatches or is missing in profile -> not eligible.
    - At least one eligibility_metadata field must successfully match.
    """
    metadata = scheme.get("eligibility_metadata", {})

    # Safety filter: if no eligibility metadata is provided, do not consider eligible.
    if not metadata:
        return False

    matched_any = False

    for key, value in metadata.items():
        # Treat explicit null as "not required".
        if value is None:
            continue

        # Required field is missing from profile -> not eligible.
        if key not in profile:
            return False

        # Required field mismatches -> not eligible.
        if profile[key] != value:
            return False

        # This required field matched successfully.
        matched_any = True

    # Must have at least one successful match.
    return matched_any


def get_eligible_schemes(profile, schemes):
    results = []
    for scheme in schemes:
        if check_eligibility(profile, scheme):
            results.append(scheme)
    return results

# ── Income eligibility helpers ──────────────────────────────────────

INCOME_BRACKET_RANGES = {
    "Below \u20b91,00,000": (0, 100_000),
    "\u20b91,00,000 - \u20b92,50,000": (100_000, 250_000),
    "\u20b92,50,000 - \u20b95,00,000": (250_000, 500_000),
    "\u20b95,00,000 - \u20b98,00,000": (500_000, 800_000),
    "Above \u20b98,00,000": (800_000, float("inf")),
}

INCOME_MATCH = "match"
INCOME_NO_MATCH = "no_match"
INCOME_UNKNOWN = "unknown"
INCOME_NOT_SPECIFIED = "not_specified"


def normalize_user_income(bracket_label):
    """Convert a profile income bracket label to (min, max) rupees.

    Returns (0, inf) for empty / 'Prefer not to say' / unrecognized labels.
    """
    if not bracket_label or bracket_label == "Prefer not to say":
        return (0, float("inf"))
    return INCOME_BRACKET_RANGES.get(bracket_label, (0, float("inf")))


def parse_income_amount(text):
    """Extract a single income threshold (in rupees) from free text.

    Supports Indian formats:
        2.5 lakh / 3 lakhs / Rs. 2,50,000 / ₹250000 / Rs 150000
    Returns float or None.
    """
    if not text:
        return None
    t = text.lower().replace(",", "").replace("\u00a0", " ")

    # X.X lakh / X lakh(s)
    m = re.search(r"(\d+(?:\.\d+)?)\s*lakh", t)
    if m:
        return float(m.group(1)) * 100_000

    # ₹X / Rs.X / Rs. X / INR X  (raw number)
    m = re.search(r"(?:\u20b9|rs\.?|inr)\s*(\d+)", t)
    if m:
        return float(m.group(1))

    # bare 4+ digit number after income-related context
    m = re.search(r"income.*?(\d{4,})", t)
    if m:
        return float(m.group(1))

    return None


def extract_income_requirement(text):
    """Find an income threshold in scheme eligibility / description text.

    Returns:
        {"type": "max"|"min"|None, "amount": float|None, "raw": str|None}
    """
    if not text:
        return {"type": None, "amount": None, "raw": None}

    t = text.lower()

    # ── max-income patterns (most common in Indian scheme data) ──
    # NOTE: We stop at ; or newline, NOT at periods -- periods appear
    # inside numbers like 2.5 and Rs. so they must not truncate the capture.
    _max_end = r"(?:[;\n]|\Z)"
    max_pats = [
        r"(?:income|family income|annual income|total income)"
        r"\s*(?:should|must|is|shall|need)?\s*"
        r"(?:not|no|does not)?\s*"
        r"(?:exceed|more than|greater than|above|over)\s*(.+?)" + _max_end,

        r"(?:income|family income|annual income)"
        r"\s*(?:should|must|is|shall)?\s*(?:be\s+)?"
        r"(?:less than|below|under|upto|up to|within|not exceeding)"
        r"\s*(.+?)" + _max_end,
    ]
    for pat in max_pats:
        m = re.search(pat, t)
        if m:
            raw_capture = m.group(1).strip().rstrip(".").strip()
            amount = parse_income_amount(raw_capture)
            if amount is not None:
                return {"type": "max", "amount": amount, "raw": m.group(0).strip()}

    # ── min-income patterns ──
    min_pats = [
        r"(?:income|family income|annual income)"
        r"\s*(?:should|must|is|shall)?\s*(?:be\s+)?"
        r"(?:above|over|more than|greater than|at least|minimum)"
        r"\s*(.+?)" + _max_end,
    ]
    for pat in min_pats:
        m = re.search(pat, t)
        if m:
            raw_capture = m.group(1).strip().rstrip(".").strip()
            amount = parse_income_amount(raw_capture)
            if amount is not None:
                return {"type": "min", "amount": amount, "raw": m.group(0).strip()}

    return {"type": None, "amount": None, "raw": None}


def evaluate_income_eligibility(user_bracket_label, scheme_text):
    """Compare user income bracket against a scheme's income requirement.

    Returns dict:
        status:    INCOME_MATCH | INCOME_NO_MATCH | INCOME_UNKNOWN | INCOME_NOT_SPECIFIED
        reason:    human-readable explanation
        scheme_income_limit: float or None
    """
    # If user did not disclose income, treat as not specified regardless of scheme.
    if not user_bracket_label or user_bracket_label == "Prefer not to say":
        return {
            "status": INCOME_NOT_SPECIFIED,
            "reason": "User did not disclose income bracket",
            "scheme_income_limit": None,
        }

    user_min, user_max = normalize_user_income(user_bracket_label)
    req = extract_income_requirement(scheme_text)

    if req["amount"] is None:
        return {
            "status": INCOME_NOT_SPECIFIED,
            "reason": "No income requirement found in scheme",
            "scheme_income_limit": None,
        }

    limit = req["amount"]
    req_type = req["type"]

    if req_type == "max":
        if user_max <= limit:
            return {
                "status": INCOME_MATCH,
                "reason": "User income range is within scheme limit",
                "scheme_income_limit": limit,
            }
        elif user_min > limit:
            return {
                "status": INCOME_NO_MATCH,
                "reason": "User income range exceeds scheme limit",
                "scheme_income_limit": limit,
            }
        else:
            return {
                "status": INCOME_UNKNOWN,
                "reason": "User income bracket may partially satisfy scheme limit",
                "scheme_income_limit": limit,
            }

    elif req_type == "min":
        if user_min >= limit:
            return {
                "status": INCOME_MATCH,
                "reason": "User income meets minimum requirement",
                "scheme_income_limit": limit,
            }
        elif user_max < limit:
            return {
                "status": INCOME_NO_MATCH,
                "reason": "User income is below minimum requirement",
                "scheme_income_limit": limit,
            }
        else:
            return {
                "status": INCOME_UNKNOWN,
                "reason": "User income bracket may partially meet minimum",
                "scheme_income_limit": limit,
            }

    return {
        "status": INCOME_NOT_SPECIFIED,
        "reason": "Could not determine income requirement type",
        "scheme_income_limit": None,
    }
