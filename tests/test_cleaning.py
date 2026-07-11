"""
Unit tests for the cleaning stage — covers the trickiest real-world
parsing cases from the actual Barcelona export (currency strings,
t/f booleans, bathrooms_text fallback).

Run with: pytest tests/
"""
import pandas as pd
import pytest

from src.cleaning.clean_data import (
    clean_price_column,
    parse_boolean_tf,
    extract_bathrooms_from_text,
)


def test_clean_price_column_strips_currency_and_commas():
    raw = pd.Series(["$409.00 ", "$1,552.00", "$397.13 ", None])
    cleaned = clean_price_column(raw)
    assert cleaned.iloc[0] == pytest.approx(409.00)
    assert cleaned.iloc[1] == pytest.approx(1552.00)
    assert cleaned.iloc[2] == pytest.approx(397.13)
    assert pd.isna(cleaned.iloc[3])


def test_parse_boolean_tf():
    raw = pd.Series(["t", "f", "t", None])
    parsed = parse_boolean_tf(raw)
    assert parsed.tolist()[:3] == [True, False, True]
    assert pd.isna(parsed.iloc[3])


def test_extract_bathrooms_from_text_uses_numeric_when_present():
    row = pd.Series({"bathrooms": 2.0, "bathrooms_text": "2 baths"})
    assert extract_bathrooms_from_text(row) == 2.0


def test_extract_bathrooms_from_text_falls_back_to_text():
    row = pd.Series({"bathrooms": None, "bathrooms_text": "1.5 shared baths"})
    assert extract_bathrooms_from_text(row) == pytest.approx(1.5)


def test_extract_bathrooms_from_text_handles_half_bath():
    row = pd.Series({"bathrooms": None, "bathrooms_text": "Half-bath"})
    assert extract_bathrooms_from_text(row) == 0.5


def test_extract_bathrooms_from_text_handles_missing():
    row = pd.Series({"bathrooms": None, "bathrooms_text": None})
    assert pd.isna(extract_bathrooms_from_text(row))
