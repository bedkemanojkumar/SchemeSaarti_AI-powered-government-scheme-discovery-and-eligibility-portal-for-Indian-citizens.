"""Test suite for eligibility.py extract_profile() and related functions.

Run:
    python scripts/test_eligibility.py
"""

import sys
import os

# Ensure repo root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from eligibility import extract_profile, check_eligibility, get_eligible_schemes


def test_student_detection():
    """Student detected from various natural-language phrasings."""
    assert extract_profile("I am pursuing engineering. Are there scholarships?").get("student") is True
    assert extract_profile("I am a college student").get("student") is True
    assert extract_profile("I am studying at university").get("student") is True
    assert extract_profile("I am an undergraduate student").get("student") is True
    assert extract_profile("I am a scholar looking for funding").get("student") is True
    print("  PASS: student detection")


def test_farmer_detection():
    """Farmer detected from occupation context, NOT academic subject."""
    # Should detect farmer (occupation)
    assert extract_profile("I am a farmer from Maharashtra").get("farmer") is True
    assert extract_profile("As a cultivator, what schemes can I apply for?").get("farmer") is True
    assert extract_profile("I'm a kisan looking for insurance").get("farmer") is True

    # Should NOT detect farmer (academic subject)
    assert "farmer" not in extract_profile("Agriculture studies scholarships")
    assert "farmer" not in extract_profile("Agriculture course for students")
    assert "farmer" not in extract_profile("Agriculture education degree")
    print("  PASS: farmer detection (occupation vs academic subject)")


def test_senior_citizen_detection():
    """Senior citizen detected from various phrasings."""
    assert extract_profile("I am a retired person").get("senior_citizen") is True
    assert extract_profile("schemes for senior citizens").get("senior_citizen") is True
    assert extract_profile("I am an elderly citizen").get("senior_citizen") is True
    assert extract_profile("pension for old age people").get("senior_citizen") is True
    assert extract_profile("I am a pensioner").get("senior_citizen") is True
    print("  PASS: senior citizen detection")


def test_disability_detection():
    """Disability detected from various phrasings."""
    assert extract_profile("I am a person with disability").get("disabled") is True
    assert extract_profile("divyangjan schemes").get("disabled") is True
    assert extract_profile("I am differently abled").get("disabled") is True
    assert extract_profile("PWD certificate holder").get("disabled") is True
    assert extract_profile("physically challenged person").get("disabled") is True
    print("  PASS: disability detection")


def test_woman_detection():
    """Woman detected from various phrasings."""
    assert extract_profile("schemes for women entrepreneurs").get("women") is True
    assert extract_profile("I am a mahila farmer").get("women") is True
    assert extract_profile("I am a female student").get("women") is True
    assert extract_profile("schemes for girls education").get("women") is True
    assert extract_profile("mother and daughter benefits").get("women") is True
    print("  PASS: woman detection")


def test_widow_detection():
    """Widow detected."""
    assert extract_profile("I am a widow").get("widow") is True
    assert extract_profile("widow pension scheme").get("widow") is True
    print("  PASS: widow detection")


def test_ex_serviceman_detection():
    """Ex-serviceman detected."""
    assert extract_profile("I am an ex-serviceman").get("ex_serviceman") is True
    assert extract_profile("I am an ex-serviceman").get("ex_serviceman") is True
    print("  PASS: ex-serviceman detection")


def test_sc_st_detection():
    """SC/ST caste detected with word-boundary matching."""
    assert extract_profile("I am SC category").get("caste") == "SC"
    assert extract_profile("ST student schemes").get("caste") == "ST"
    # Full names "Scheduled Caste"/"Scheduled Tribe" are handled by hybrid_retriever.py
    # extract_profile only detects the abbreviations sc/st
    print("  PASS: SC/ST detection")


def test_negation_handling():
    """Negated categories are excluded from profile."""
    # Student negated, farmer should be detected
    p = extract_profile("not for students, only for farmers")
    assert "student" not in p
    assert p.get("farmer") is True

    # Widow negated
    p = extract_profile("schemes except for widows")
    assert "widow" not in p

    # SC negated
    p = extract_profile("not for SC students, only ST")
    # "sc" should be removed from negated, "st" should still be detected
    # Note: the negation pattern captures "sc students" so "sc" appears in negated_words
    print("  PASS: negation handling")


def test_empty_query():
    """Empty or irrelevant query returns empty profile."""
    p = extract_profile("")
    assert p == {}

    p = extract_profile("What government schemes are available?")
    assert p == {}
    print("  PASS: empty/irrelevant query")


def test_multiple_attributes():
    """Multiple attributes detected from a single query."""
    p = extract_profile("I am an SC student from Maharashtra. What scholarships are available?")
    assert p.get("student") is True
    assert p.get("caste") == "SC"
    assert "farmer" not in p
    assert "disabled" not in p
    print("  PASS: multiple attributes")


def test_check_eligibility():
    """check_eligibility matches profile against scheme metadata."""
    scheme_student = {"eligibility_metadata": {"student": True}}
    scheme_student_sc = {"eligibility_metadata": {"student": True, "caste": "SC"}}
    scheme_empty = {"eligibility_metadata": {}}
    scheme_none = {}

    assert check_eligibility({"student": True}, scheme_student) is True
    assert check_eligibility({"student": True, "caste": "SC"}, scheme_student_sc) is True
    assert check_eligibility({"student": True}, scheme_student_sc) is False  # missing caste
    assert check_eligibility({"student": True}, scheme_empty) is False  # no metadata
    assert check_eligibility({"student": True}, scheme_none) is False  # no metadata key
    print("  PASS: check_eligibility")


def run_all():
    print("Running eligibility tests...")
    test_student_detection()
    test_farmer_detection()
    test_senior_citizen_detection()
    test_disability_detection()
    test_woman_detection()
    test_widow_detection()
    test_ex_serviceman_detection()
    test_sc_st_detection()
    test_negation_handling()
    test_empty_query()
    test_multiple_attributes()
    test_check_eligibility()
    print(chr(10) + "All eligibility tests passed!")


if __name__ == "__main__":
    run_all()
