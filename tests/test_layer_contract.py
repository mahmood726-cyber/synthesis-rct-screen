import pytest

from srs.layers.base import check_contract, fail_closed, make
from srs.records import Record


def recs():
    return [Record("r", "1", title="a", abstract="x"), Record("r", "2", title="b", abstract=None)]


def test_contract_accepts_good_output():
    rs = recs()
    check_contract(rs, [make(rs[0], "L2_pico", "EXCLUDE", score=0.01), fail_closed(rs[1], "L2_pico", "boom")],
                   "L2_pico")


def test_contract_rejects_missing_record():
    rs = recs()
    with pytest.raises(RuntimeError, match="one-to-one"):
        check_contract(rs, [make(rs[0], "L2_pico", "HUMAN")], "L2_pico")


def test_contract_rejects_excluding_missing_abstract():
    rs = recs()
    with pytest.raises(RuntimeError, match="no abstract"):
        check_contract(rs, [make(rs[0], "L3_llm", "HUMAN"), make(rs[1], "L3_llm", "EXCLUDE")], "L3_llm")


def test_fail_closed_is_human_and_flagged():
    d = fail_closed(recs()[0], "L1_rct", "timeout")
    assert d.route == "HUMAN" and "layer_error" in d.flags
