"""Unit tests for income eligibility helpers in eligibility.py."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eligibility import (
    normalize_user_income,
    parse_income_amount,
    extract_income_requirement,
    evaluate_income_eligibility,
    INCOME_MATCH,
    INCOME_NO_MATCH,
    INCOME_UNKNOWN,
    INCOME_NOT_SPECIFIED,
)


# ── normalize_user_income ──────────────────────────────────────────

def test_normalize_below_1l():
    assert normalize_user_income("Below \u20b91,00,000") == (0, 100_000)

def test_normalize_1_to_2_5l():
    assert normalize_user_income("\u20b91,00,000 - \u20b92,50,000") == (100_000, 250_000)

def test_normalize_2_5_to_5l():
    assert normalize_user_income("\u20b92,50,000 - \u20b95,00,000") == (250_000, 500_000)

def test_normalize_5_to_8l():
    assert normalize_user_income("\u20b95,00,000 - \u20b98,00,000") == (500_000, 800_000)

def test_normalize_above_8l():
    assert normalize_user_income("Above \u20b98,00,000") == (800_000, float("inf"))

def test_normalize_prefer_not():
    assert normalize_user_income("Prefer not to say") == (0, float("inf"))

def test_normalize_empty():
    assert normalize_user_income(None) == (0, float("inf"))
    assert normalize_user_income("") == (0, float("inf"))


# ── parse_income_amount ────────────────────────────────────────────

def test_parse_lakh_decimal():
    assert parse_income_amount("income should not exceed \u20b92.5 lakh") == 250_000

def test_parse_lakh_integer():
    assert parse_income_amount("below 3 lakh") == 300_000

def test_parse_lakhs_plural():
    assert parse_income_amount("\u20b92.5 lakhs") == 250_000

def test_parse_rs_comma():
    assert parse_income_amount("Rs. 2,50,000") == 250_000

def test_parse_rs_plain():
    assert parse_income_amount("Rs 150000") == 150_000

def test_parse_rs_dot():
    assert parse_income_amount("Rs. 250000") == 250_000

def test_parse_bare_number():
    assert parse_income_amount("income below 300000") == 300_000

def test_parse_none():
    assert parse_income_amount(None) is None
    assert parse_income_amount("") is None

def test_parse_no_number():
    assert parse_income_amount("no income mentioned here") is None


# ── extract_income_requirement ─────────────────────────────────────

def test_extract_max_lakh():
    r = extract_income_requirement("Annual family income should not exceed \u20b92.5 lakh.")
    assert r["type"] == "max"
    assert r["amount"] == 250_000

def test_extract_max_below():
    r = extract_income_requirement("Family income should be below 3 lakh.")
    assert r["type"] == "max"
    assert r["amount"] == 300_000

def test_extract_max_not_exceeding():
    r = extract_income_requirement("Income should not exceed Rs. 2,50,000.")
    assert r["type"] == "max"
    assert r["amount"] == 250_000

def test_extract_min_above():
    r = extract_income_requirement("Annual income should be above 2 lakh.")
    assert r["type"] == "min"
    assert r["amount"] == 200_000

def test_extract_none():
    r = extract_income_requirement("Must be a resident of Maharashtra.")
    assert r["type"] is None
    assert r["amount"] is None

def test_extract_empty():
    r = extract_income_requirement("")
    assert r["type"] is None


# ── evaluate_income_eligibility ────────────────────────────────────

# 8 required test cases from the spec

def test_eval_match_below_vs_2_5l():
    """Below 1L user vs scheme limit 2.5L -> MATCH"""
    r = evaluate_income_eligibility("Below \u20b91,00,000", "Income should not exceed \u20b92.5 lakh.")
    assert r["status"] == INCOME_MATCH

def test_eval_match_1_to_2_5l_vs_2_5l():
    """1-2.5L user vs scheme limit 2.5L -> MATCH"""
    r = evaluate_income_eligibility("\u20b91,00,000 - \u20b92,50,000", "Income should not exceed \u20b92.5 lakh.")
    assert r["status"] == INCOME_MATCH

def test_eval_unknown_2_5_to_5l_vs_2_5l():
    """2.5-5L user vs scheme limit 2.5L -> UNKNOWN"""
    r = evaluate_income_eligibility("\u20b92,50,000 - \u20b95,00,000", "Income should not exceed \u20b92.5 lakh.")
    assert r["status"] == INCOME_UNKNOWN

def test_eval_nomatch_above_8l_vs_2_5l():
    """Above 8L user vs scheme limit 2.5L -> NO_MATCH"""
    r = evaluate_income_eligibility("Above \u20b98,00,000", "Income should not exceed \u20b92.5 lakh.")
    assert r["status"] == INCOME_NO_MATCH

def test_eval_unknown_1_to_2_5l_vs_1_5l():
    """1-2.5L user vs scheme limit 1.5L -> UNKNOWN"""
    r = evaluate_income_eligibility("\u20b91,00,000 - \u20b92,50,000", "Income should not exceed \u20b91.5 lakh.")
    assert r["status"] == INCOME_UNKNOWN

def test_eval_nomatch_2_5_to_5l_vs_1_5l():
    """2.5-5L user vs scheme limit 1.5L -> NO_MATCH"""
    r = evaluate_income_eligibility("\u20b92,50,000 - \u20b95,00,000", "Income should not exceed \u20b91.5 lakh.")
    assert r["status"] == INCOME_NO_MATCH

def test_eval_not_specified_no_income():
    """Any user vs no income requirement -> NOT_SPECIFIED"""
    r = evaluate_income_eligibility("Below \u20b91,00,000", "Must be a resident of Maharashtra.")
    assert r["status"] == INCOME_NOT_SPECIFIED

def test_eval_not_specified_prefer_not():
    """Prefer not to say vs scheme limit 2.5L -> NOT_SPECIFIED"""
    r = evaluate_income_eligibility("Prefer not to say", "Income should not exceed \u20b92.5 lakh.")
    assert r["status"] == INCOME_NOT_SPECIFIED


# ── run all tests ──────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"  ERROR {t.__name__}: {e}")
    print(f"\n{passed} passed, {failed} failed out of {len(tests)} tests")
    sys.exit(1 if failed else 0)
