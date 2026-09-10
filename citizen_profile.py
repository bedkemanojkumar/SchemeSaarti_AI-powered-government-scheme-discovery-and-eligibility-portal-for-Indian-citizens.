"""
Citizen Profile Builder.

Captures a structured profile via dropdowns and turns it into (a) a query
augmentation string merged with the citizen's free-text query, and (b) an
explicit filter/boost dict passed straight into hybrid_search's existing
rerank signals -- so this reuses hybrid_retriever's state/intent/category
matching instead of re-implementing eligibility logic in a second place.

Storage: session-only by design (see CitizenProfile.to_dict /
from_dict -- plain-dict round trip is deliberate so a persistence layer
can be dropped in later without touching this module).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Dropdown options. Kept in sync with what hybrid_retriever.py / the
# enriched_schemes.json eligibility_metadata actually tracks (see the SC/ST
# caste values and INTENT_GROUPS keys) -- an option here that retrieval
# can't act on would be a silent dead end for the citizen filling the form.
# ---------------------------------------------------------------------------

STATE_OPTIONS: List[str] = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
    "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya",
    "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim",
    "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand",
    "West Bengal", "Delhi", "Jammu and Kashmir", "Ladakh", "Puducherry",
    "Chandigarh",
]

# Maps to eligibility_metadata["caste"] values (SC/ST only are structured
# today -- OBC/General/VJNT have no structured signal in enriched_schemes.json
# yet, so they're offered here but will fall back to hybrid_retriever's
# regex-based category detection rather than a structured override).
CASTE_CATEGORY_OPTIONS: List[str] = ["SC", "ST", "OBC", "VJNT", "General", "Prefer not to say"]

GENDER_OPTIONS: List[str] = ["Woman", "Man", "Other", "Prefer not to say"]

# Occupation maps to hybrid_retriever's INTENT_GROUPS keys where possible
# (student/farmer/entrepreneur/worker); "Other" intentionally has no mapping.
OCCUPATION_OPTIONS: List[str] = [
    "Student", "Farmer", "Entrepreneur / business owner", "Salaried worker",
    "Daily wage / construction worker", "Unemployed", "Retired", "Other",
]

INCOME_BRACKET_OPTIONS: List[str] = [
    "Below ₹1,00,000", "₹1,00,000 - ₹2,50,000", "₹2,50,000 - ₹5,00,000",
    "₹5,00,000 - ₹8,00,000", "Above ₹8,00,000", "Prefer not to say",
]

DISABILITY_OPTIONS: List[str] = ["Yes", "No", "Prefer not to say"]

AGE_BRACKET_OPTIONS: List[str] = [
    "Below 18", "18-25", "26-40", "41-59", "60 and above",
]

_OCCUPATION_TO_INTENT = {
    "Student": "student",
    "Farmer": "farmer",
    "Entrepreneur / business owner": "entrepreneur",
    "Salaried worker": "worker",
    "Daily wage / construction worker": "worker",
}

# Clean phrasing for the query fragment -- kept separate from the dropdown
# label so "Entrepreneur / business owner" doesn't get echoed verbatim
# (with the slash) into a sentence handed to hybrid_retriever.
_OCCUPATION_TO_PHRASE = {
    "Student": "student",
    "Farmer": "farmer",
    "Entrepreneur / business owner": "entrepreneur",
    "Salaried worker": "salaried worker",
    "Daily wage / construction worker": "construction worker",
}

_CASTE_TO_CATEGORY = {"SC": "sc", "ST": "st", "OBC": "obc", "VJNT": "vjnt"}


@dataclass
class CitizenProfile:
    state: Optional[str] = None
    caste_category: Optional[str] = None
    gender: Optional[str] = None
    occupation: Optional[str] = None
    income_bracket: Optional[str] = None
    has_disability: Optional[str] = None
    age_bracket: Optional[str] = None

    # ---- plain-dict round trip: deliberate seam for a future persistence
    # layer (session dict today, DB row later) without changing this class.
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CitizenProfile":
        known = {f: data.get(f) for f in cls.__dataclass_fields__}
        return cls(**known)

    def is_empty(self) -> bool:
        return not any(v and v != "Prefer not to say" for v in self.to_dict().values())

    # ---- (a) query augmentation: merged with the citizen's free-text query
    def to_query_fragment(self) -> str:
        """Turn filled fields into natural-language fragments that
        hybrid_retriever's existing detect_state/detect_intents/
        detect_categories can pick up exactly like free text -- no new
        parsing logic needed on the retrieval side.
        """
        parts: List[str] = []
        if self.state:
            parts.append(f"in {self.state}")
        if self.gender == "Woman":
            parts.append("for a woman")
        elif self.gender == "Man":
            parts.append("for a man")
        if self.occupation and self.occupation not in ("Other", "Unemployed", "Retired"):
            phrase = _OCCUPATION_TO_PHRASE.get(self.occupation, self.occupation.lower())
            parts.append(f"for a {phrase}")
        elif self.occupation == "Retired":
            parts.append("for a senior citizen")
        if self.caste_category and self.caste_category not in ("General", "Prefer not to say"):
            parts.append(f"for {self.caste_category} category")
        if self.has_disability == "Yes":
            parts.append("for a person with disability")
        if self.age_bracket == "60 and above":
            parts.append("for a senior citizen")
        return " ".join(parts)

    def merge_with_query(self, free_text_query: str) -> str:
        fragment = self.to_query_fragment()
        if not fragment:
            return free_text_query
        return f"{free_text_query.strip()} {fragment}".strip()

    # ---- (b) explicit filter/boost dict, for callers that want to bypass
    # free-text parsing and pass structured constraints straight through.
    def to_retrieval_filters(self) -> Dict[str, Any]:
        filters: Dict[str, Any] = {}
        if self.state:
            filters["state"] = self.state
        intents = set()
        if self.occupation in _OCCUPATION_TO_INTENT:
            intents.add(_OCCUPATION_TO_INTENT[self.occupation])
        if self.gender == "Woman":
            intents.add("woman")
        if self.has_disability == "Yes":
            intents.add("disability")
        if self.age_bracket == "60 and above" or self.occupation == "Retired":
            intents.add("senior_citizen")
        if intents:
            filters["intents"] = sorted(intents)
        if self.caste_category in _CASTE_TO_CATEGORY:
            filters["categories"] = [_CASTE_TO_CATEGORY[self.caste_category]]
        return filters


def profile_form_schema() -> Dict[str, List[str]]:
    """Field -> dropdown options, for rendering the form in app.py."""
    return {
        "state": STATE_OPTIONS,
        "caste_category": CASTE_CATEGORY_OPTIONS,
        "gender": GENDER_OPTIONS,
        "occupation": OCCUPATION_OPTIONS,
        "income_bracket": INCOME_BRACKET_OPTIONS,
        "has_disability": DISABILITY_OPTIONS,
        "age_bracket": AGE_BRACKET_OPTIONS,
    }


def get_recommendations(profile: "CitizenProfile", query: str, top_k: int = 5):
    """Single entry point: profile + free-text query -> filtered scheme results.

    This is deliberately thin. hybrid_search() already hard-filters (not just
    reranks) on state and beneficiary-category conflicts once they're present
    in the query text -- see hybrid_retriever.py's "State-aware availability
    gate" and the category_conflict exclusion. So filtering by profile just
    means: fold the profile into the query text via merge_with_query(), then
    let hybrid_search's existing gates do the real work. No duplicate
    eligibility logic lives here.

    Import is local so citizen_profile.py has no hard dependency on
    hybrid_retriever's heavier deps (faiss, sentence-transformers) unless a
    caller actually asks for recommendations.
    """
    from hybrid_retriever import hybrid_search

    merged_query = profile.merge_with_query(query) if not profile.is_empty() else query
    return hybrid_search(merged_query, top_k=top_k)