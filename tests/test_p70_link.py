import pytest

from srs.p70 import link as L

REFS = [
    {"pmid": "1", "surname": "carter", "year": 1970, "title": "Hypotensive therapy in stroke survivors"},
    {"pmid": "2", "surname": "coope", "year": 1986, "title": "Randomised trial of treatment of hypertension"},
    {"pmid": "3", "surname": "smith", "year": 2001, "title": "A trial"},
    {"pmid": "4", "surname": "smith", "year": 2001, "title": "Another report"},
    {"pmid": "5", "surname": "vandervalk", "year": 2010, "title": "x"},
    {"pmid": "6", "surname": "beckett", "year": 2008, "title": "Treatment of hypertension in patients 80 years "
                                                                   "of age or older (HYVET)"},
    {"pmid": "7", "surname": "jones", "year": 1999, "title": "y"},
]


@pytest.mark.parametrize("label,expected", [
    ("Carter 1970", {"key": "carter", "year": 1970, "suffix": ""}),
    ("Smith 2001a", {"key": "smith", "year": 2001, "suffix": "a"}),
    ("van der Valk 2010", {"key": "vandervalk", "year": 2010}),
    ("Müller 2005", {"key": "muller", "year": 2005}),
    ("Smith (PROBE trial) 2003", {"key": "smith", "year": 2003}),
])
def test_parse_label(label, expected):
    p = L.parse_label(label)
    for k, v in expected.items():
        assert p[k] == v


def test_unparseable_label_is_none_confidence():
    assert L.parse_label("Unpublished data") is None
    assert L.match_label(None, REFS)["confidence"] == "none"


def test_first_author_surname():
    assert L.first_author_surname("Carter AB, Jones C.") == "carter"
    assert L.first_author_surname("van der Valk P, X Y.") == "vandervalk"
    assert L.first_author_surname("Wassertheil-Smoller S, Fann C") == "wassertheilsmoller"


def test_unique_exact_match_is_high():
    m = L.match_label(L.parse_label("Carter 1970"), REFS)
    assert m == {"pmid": "1", "confidence": "high", "method": "surname+year unique in review refs",
                 "evidence": ["1"]}


def test_ambiguous_is_low_never_high():
    m = L.match_label(L.parse_label("Smith 2001a"), REFS)
    assert m["confidence"] == "low" and m["pmid"] is None and m["evidence"] == ["3", "4"]


def test_year_off_by_one_is_medium_only():
    m = L.match_label(L.parse_label("Jones 2000"), REFS)
    assert m["confidence"] == "medium" and m["pmid"] == "7"


def test_acronym_title_match_is_medium():
    m = L.match_label(L.parse_label("HYVET 2008"), REFS)
    assert m["confidence"] == "medium" and m["pmid"] == "6"


def test_wrong_year_and_unknown_name_are_none():
    assert L.match_label(L.parse_label("Carter 1975"), REFS)["confidence"] == "none"
    assert L.match_label(L.parse_label("Nobody 1970"), REFS)["confidence"] == "none"


def test_landmark_rules():
    rows = [
        {"Analysis.group": "1", "Analysis.number": "1", "Subgroup": "", "Subgroup.number": "",
         "Study": "A 2000", "Weight": "10", "Experimental.N": "50", "Control.N": "50"},
        {"Analysis.group": "1", "Analysis.number": "1", "Subgroup": "", "Subgroup.number": "",
         "Study": "B 2001", "Weight": "10", "Experimental.N": "80", "Control.N": "80"},   # tie -> larger N
        {"Analysis.group": "1", "Analysis.number": "2", "Subgroup": "", "Subgroup.number": "",
         "Study": "C 2002", "Weight": "90", "Experimental.N": "9", "Control.N": "9"},     # not first analysis
        {"Analysis.group": "1", "Analysis.number": "1", "Subgroup": "men", "Subgroup.number": "1",
         "Study": "D 2003", "Weight": "99", "Experimental.N": "9", "Control.N": "9"},     # subgroup row loses
    ]
    assert L.landmark_label(rows) == "B 2001"


def test_criteria_from_title_is_short_and_structured():
    c = L.criteria_from_title("p70:CD000001", "10.1002/x", "Aspirin versus placebo for migraine in adults.",
                              ["Pain free at 2 h", "Adverse events", "Relapse", "Other"])
    assert c["intervention"] == "Aspirin" and c["comparator"] == "placebo"
    assert c["population"] == "migraine in adults" and c["design"] == "RCT"
    assert c["outcomes"] == "Pain free at 2 h; Adverse events; Relapse"
    from srs.records import Criteria
    Criteria(**c).validate()


def test_html_error_page_is_rejected():
    with pytest.raises(ValueError, match="HTML"):
        L._validate(b"<!DOCTYPE html><html>busy</html>", "json", "u")
    with pytest.raises(Exception):
        L._validate(b"{not json", "json", "u")


def test_review_id():
    assert L.review_id_of("10.1002/14651858.CD000028.pub4") == "p70:CD000028"


def test_trailing_acronym_label_parses_and_matches_title_at_most_medium():
    p = L.parse_label("Carson 2011 (FOCUS)")
    assert p["key"] == "carson" and p["year"] == 2011 and p["alt"] == "FOCUS"
    refs = [{"pmid": "9", "surname": "other", "year": 2011, "title": "Liberal or restrictive transfusion (FOCUS)"}]
    m = L.match_label(p, refs)
    assert m["confidence"] == "medium" and m["pmid"] == "9"
    # surname+year still wins (high) when present
    refs.append({"pmid": "10", "surname": "carson", "year": 2011, "title": "z"})
    assert L.match_label(p, refs)["confidence"] == "high"


def test_registry_id_label_is_unparseable_not_guessed():
    assert L.parse_label("ISRCTN82719233") is None
    assert L.parse_label("EUCTR2006-005581-39-BE") is None
