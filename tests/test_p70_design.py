from srs.p70.design import classify


def test_cd013800_style_nrsi_is_non_randomised():
    assert classify("Synthetic criteria: RCTs and NRSIs comparing treatment A with treatment B.")["design"] == "non_randomised"


def test_prognostic_cohort_is_non_randomised():
    out = classify("Synthetic criteria: a prospective cohort or prognosis study nested in a trial.")
    assert out["design"] == "non_randomised" and "cohort" in out["matched"]


def test_quasi_randomised_is_rct_quasi():
    assert classify("Randomised and quasi-randomised controlled trials.")["design"] == "rct_quasi"


def test_plain_rct_is_rct_only():
    assert classify("Randomised controlled trials comparing X with placebo in adults.")["design"] == "rct_only"


def test_missing_text_is_unknown_not_dropped():
    assert classify(None)["design"] == "unknown" and classify("  ")["design"] == "unknown"
