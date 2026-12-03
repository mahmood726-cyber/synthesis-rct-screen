"""L3 tests with a FAKE client (no network). One live smoke test, opt-in via SRS_LIVE_OLLAMA=1."""
import json
import os

import pytest

from srs.layers.base import check_contract
from srs.layers.l3_llm import (CRITERIA_KEYS, L3LLM, LLMTimeout, LLMUnavailable, OllamaClient,
                               load_verbatim_criteria, parse_reply, quote_check, record_text)
from srs.records import Criteria, Record

ABSTRACT = ("We conducted a retrospective cohort study of 412 adults with type 2 diabetes "
            "treated with metformin in primary care. HbA1c fell by 0.8% at 12 months.")
CRIT = Criteria("rv", population="adults with type 2 diabetes", intervention="metformin",
                comparator="placebo", outcomes="HbA1c", design="RCT")


RULE = "Exclude retrospective cohort studies."
VERBATIM = {"rv": RULE}


def rec(i="1", abstract=ABSTRACT, title="Metformin in primary care"):
    return Record("rv", i, title=title, abstract=abstract)


def reply(verdict="exclude", design=("violates", "retrospective cohort study"),
          rule_quote=RULE, **over):
    crit = {k: {"assessment": "meets", "abstract_quote": "adults with type 2 diabetes"} for k in CRITERIA_KEYS}
    crit["design"] = {"assessment": design[0], "abstract_quote": design[1]}
    for k, v in over.items():
        crit[k] = {"assessment": v[0], "abstract_quote": v[1]}
    for c in crit.values():
        c["rule_quote"] = rule_quote if c["assessment"] == "violates" else ""
    return json.dumps({"criteria": crit, "verdict": verdict})


class FakeClient:
    def __init__(self, content=None, exc=None, resp=None, model_exc=None):
        self.content, self.exc, self.resp, self.model_exc = content, exc, resp, model_exc
        self.requests = []

    def model_id(self, model):
        if self.model_exc:
            raise self.model_exc
        return f"{model}@abcdef123456"

    def chat(self, request):
        self.requests.append(request)
        if self.exc:
            raise self.exc
        if self.resp is not None:
            return self.resp
        return {"message": {"role": "assistant", "content": self.content}, "done": True,
                "done_reason": "stop", "prompt_eval_count": 300, "eval_count": 120}


def layer(client, tmp_path, **kw):
    kw.setdefault("verbatim_criteria", VERBATIM)
    return L3LLM(client=client, cache_dir=tmp_path / "l3", **kw)


def one(client, tmp_path, r=None, crit=CRIT, **kw):
    r = r or rec()
    ds = layer(client, tmp_path, **kw).decide([r], crit)
    check_contract([r], ds, "L3_llm")
    return ds[0]


# ------------------------------------------------------------------ the one exclusion path

def test_wellformed_violation_with_real_quote_excludes(tmp_path):
    d = one(FakeClient(reply()), tmp_path)
    assert d.route == "EXCLUDE"
    assert "llm_violation_verified" in d.flags
    assert "retrospective cohort study" in d.reason
    assert d.model == "ollama:qwen3:4b@abcdef123456"


def test_quote_case_difference_fails_verification(tmp_path):
    d = one(FakeClient(reply(design=("violates", "Retrospective cohort study"))), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_quote_not_found"]


@pytest.mark.parametrize("abstract,quote", [
    ("A retrospective\u00a0cohort\nstudy of adults.", "  retrospective   cohort\tstudy "),
    ("An observational e\u0301tude of adults.", "observational \u00e9tude"),
])
def test_quote_matching_normalises_only_whitespace_and_nfc(abstract, quote, tmp_path):
    d = one(FakeClient(reply(design=("violates", quote))), tmp_path, r=rec(abstract=abstract))
    assert d.route == "EXCLUDE"


def test_quote_may_come_from_title(tmp_path):
    r = rec(title="A retrospective cohort study of metformin")
    d = one(FakeClient(reply(design=("violates", "A retrospective cohort study"))), tmp_path, r=r)
    assert d.route == "EXCLUDE"


# ------------------------------------------------------------------ hallucination / quote failures

def test_hallucinated_quote_does_not_exclude(tmp_path):
    d = one(FakeClient(reply(design=("violates", "this was a non-randomised observational study"))), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_quote_not_found"]
    assert "raw=" in d.reason


def test_missing_quote_does_not_exclude(tmp_path):
    d = one(FakeClient(reply(design=("violates", ""))), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_missing_quote"]


def test_trivially_short_quote_does_not_exclude(tmp_path):
    d = one(FakeClient(reply(design=("violates", "study"))), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_quote_too_short"]


def test_one_hallucinated_quote_among_two_violations_does_not_exclude(tmp_path):
    d = one(FakeClient(reply(comparator=("violates", "compared with insulin glargine"))), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_quote_not_found"]


def test_elided_quote_does_not_verify():
    src = record_text(rec())
    assert quote_check("retrospective cohort study ... treated with metformin", src) == "llm_quote_not_found"
    assert quote_check("treated with metformin ... retrospective cohort study", src) == "llm_quote_not_found"


def test_quote_checked_against_sent_text_not_other_fields(tmp_path):
    # journal / mesh are NOT sent to the model, so a quote from them must not verify
    r = rec()
    r.journal = "Journal of Retrospective Observational Designs"
    fc = FakeClient(reply(design=("violates", "Retrospective Observational Designs")))
    d = one(fc, tmp_path, r=r)
    assert d.route == "HUMAN" and d.flags == ["llm_quote_not_found"]
    assert "Retrospective Observational" not in json.dumps(fc.requests)


# ------------------------------------------------------------------ non-violation verdicts

def test_unclear_routes_human(tmp_path):
    d = one(FakeClient(reply(verdict="unclear", design=("unclear", ""))), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_unclear"]


def test_all_meets_routes_human(tmp_path):
    d = one(FakeClient(reply(verdict="include", design=("meets", "retrospective cohort study"))), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_no_violation"]


def test_violation_with_non_exclude_verdict_is_inconsistent(tmp_path):
    d = one(FakeClient(reply(verdict="unclear")), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_inconsistent"]


def test_exclude_verdict_without_violation_routes_human(tmp_path):
    d = one(FakeClient(reply(verdict="exclude", design=("unclear", ""))), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_unclear"]


def test_violation_of_unspecified_criterion_does_not_exclude(tmp_path):
    crit = Criteria("rv", population="adults with type 2 diabetes", intervention="metformin",
                    comparator="", outcomes="HbA1c", design="any")
    d = one(FakeClient(reply(design=("meets", "retrospective cohort study"),
                             comparator=("violates", "treated with metformin in primary care"))),
            tmp_path, crit=crit)
    assert d.route == "HUMAN" and d.flags == ["llm_violates_unspecified"]


# ------------------------------------------------------------------ fail-closed paths

def test_missing_abstract_never_excluded_and_model_not_called(tmp_path):
    fc = FakeClient(reply())
    d = one(fc, tmp_path, r=rec(abstract=None))
    assert d.route == "HUMAN" and d.flags == ["missing_abstract"] and fc.requests == []


@pytest.mark.parametrize("content", ["not json at all", "", "[1,2]", '{"verdict":"exclude"}',
                                     '{"criteria":{}, "verdict":"exclude"}',
                                     reply().replace('"violates"', '"VIOLATED"'),
                                     reply().replace('"exclude"', '"definitely exclude"'),
                                     # a DIFFERENT JSON shape (e.g. another component's) must not parse
                                     '{"findings":[{"verdict":"exclude"}]}'])
def test_unparseable_or_wrong_shape_routes_human_with_raw(content, tmp_path):
    d = one(FakeClient(content), tmp_path)
    assert d.route == "HUMAN" and "llm_parse_error" in d.flags and "layer_error" in d.flags
    assert "raw=" in d.reason


def test_thinking_block_is_stripped(tmp_path):
    d = one(FakeClient("<think>\nhmm, it says cohort\n</think>\n" + reply()), tmp_path)
    assert d.route == "EXCLUDE"


def test_code_fenced_json_is_accepted(tmp_path):
    d = one(FakeClient("```json\n" + reply() + "\n```"), tmp_path)
    assert d.route == "EXCLUDE"


def test_timeout_routes_human(tmp_path):
    d = one(FakeClient(exc=LLMTimeout("timeout after 600s")), tmp_path)
    assert d.route == "HUMAN" and "llm_timeout" in d.flags


def test_model_down_routes_human(tmp_path):
    d = one(FakeClient(model_exc=LLMUnavailable("unreachable")), tmp_path)
    assert d.route == "HUMAN" and "llm_unavailable" in d.flags


def test_unexpected_exception_routes_human(tmp_path):
    d = one(FakeClient(exc=ZeroDivisionError("boom")), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["layer_error"]


def test_non_dict_response_routes_human(tmp_path):
    d = one(FakeClient(resp=["oops"]), tmp_path)
    assert d.route == "HUMAN" and "layer_error" in d.flags


def test_output_truncated_routes_human(tmp_path):
    resp = {"message": {"content": reply()[:80]}, "done": True, "done_reason": "length"}
    d = one(FakeClient(resp=resp), tmp_path)
    assert d.route == "HUMAN" and "llm_output_truncated" in d.flags


def test_context_truncation_routes_human_even_with_valid_violation(tmp_path):
    resp = {"message": {"content": reply()}, "done": True, "done_reason": "stop",
            "prompt_eval_count": 4096}
    d = one(FakeClient(resp=resp), tmp_path)
    assert d.route == "HUMAN" and "llm_context_truncated" in d.flags


def test_real_client_unreachable_host_fails_closed(tmp_path):
    client = OllamaClient(host="http://127.0.0.1:9", timeout=2, retries=1, backoff=0)
    d = one(client, tmp_path)
    assert d.route == "HUMAN" and "llm_unavailable" in d.flags


# ------------------------------------------------------------------ contract, request, cache

def test_contract_many_records_one_decision_each(tmp_path):
    rs = [rec("1"), rec("2", abstract=None), rec("3")]
    ds = layer(FakeClient(reply()), tmp_path).decide(rs, CRIT)
    check_contract(rs, ds, "L3_llm")
    assert [d.route for d in ds] == ["EXCLUDE", "HUMAN", "EXCLUDE"]


def test_request_is_deterministic_structured_and_unthinking(tmp_path):
    fc = FakeClient(reply())
    one(fc, tmp_path)
    req = fc.requests[0]
    assert req["options"]["temperature"] == 0 and isinstance(req["options"]["seed"], int)
    assert req["think"] is False and req["stream"] is False
    assert req["format"]["required"] == ["criteria", "verdict"]
    assert record_text(rec()) in req["messages"][1]["content"]


def test_cache_hit_skips_model_and_gives_same_decision(tmp_path):
    fc = FakeClient(reply())
    lay = layer(fc, tmp_path)
    a = lay.decide([rec()], CRIT)[0]
    b = lay.decide([rec()], CRIT)[0]
    assert len(fc.requests) == 1 and a.route == b.route == "EXCLUDE"
    assert len(list((tmp_path / "l3").glob("*.json"))) == 1


def test_cache_key_depends_on_model_and_prompt(tmp_path):
    lay = layer(FakeClient(reply()), tmp_path)
    r1 = lay.build_request(rec(), CRIT)
    r2 = lay.build_request(rec(abstract=ABSTRACT + " Extra."), CRIT)
    assert lay._cache_key("m@1", r1) != lay._cache_key("m@1", r2)
    assert lay._cache_key("m@1", r1) != lay._cache_key("m@2", r1)


def test_errors_are_not_cached(tmp_path):
    lay = layer(FakeClient(exc=LLMTimeout("t")), tmp_path)
    lay.decide([rec()], CRIT)
    assert list((tmp_path / "l3").glob("*.json")) == []


@pytest.mark.parametrize("field", ["abstract_quote", "rule_quote"])
def test_parse_reply_rejects_non_string_quote(field):
    bad = json.loads(reply())
    bad["criteria"]["design"][field] = 7
    with pytest.raises(ValueError):
        parse_reply(json.dumps(bad))


# ------------------------------------------------------------------ live (opt-in)

@pytest.mark.skipif(os.environ.get("SRS_LIVE_OLLAMA") != "1", reason="set SRS_LIVE_OLLAMA=1 to hit Ollama")
def test_live_smoke(tmp_path):
    lay = L3LLM(model_name=os.environ.get("SRS_L3_MODEL", "qwen3:4b"), cache_dir=tmp_path / "l3",
                use_cache=False, verbatim_criteria=VERBATIM)
    r = rec()
    d = lay.decide([r], CRIT)[0]
    check_contract([r], [d], "L3_llm")
    print("\nLIVE DECISION:", d)
    assert d.model.startswith("ollama:") and "unresolved" not in d.model
    assert "layer_error" not in d.flags, d.reason


@pytest.mark.parametrize("rule,flag", [
    ("Exclude non-randomised studies.", "llm_rule_quote_not_found"),
    (RULE.lower(), "llm_rule_quote_not_found"),
    ("", "llm_missing_rule_quote"),
    (" \t\n", "llm_missing_rule_quote"),
    ("Exclude", "llm_quote_too_short"),
])
def test_rule_quote_must_verify(rule, flag, tmp_path):
    d = one(FakeClient(reply(rule_quote=rule)), tmp_path)
    assert d.route == "HUMAN" and d.flags == [flag]
    assert "raw=" in d.reason


@pytest.mark.parametrize("field,flag", [
    ("abstract_quote", "llm_missing_quote"),
    ("rule_quote", "llm_missing_rule_quote"),
])
def test_omitted_quote_field_routes_human(field, flag, tmp_path):
    data = json.loads(reply())
    del data["criteria"]["design"][field]
    d = one(FakeClient(json.dumps(data)), tmp_path)
    assert d.route == "HUMAN" and d.flags == [flag]


@pytest.mark.parametrize("mapping", [None, {}, {"other": RULE}, {"rv": ""}, {"rv": " \n\t"}])
def test_no_verbatim_criteria_routes_human_without_model_call(mapping, tmp_path):
    fc = FakeClient(reply(), model_exc=AssertionError("must not contact model"))
    d = one(fc, tmp_path, verbatim_criteria=mapping)
    assert d.route == "HUMAN" and d.flags == ["llm_no_verbatim_criteria"]
    assert fc.requests == []


def test_constructor_defaults_to_no_verbatim_criteria(tmp_path):
    fc = FakeClient(reply(), model_exc=AssertionError("must not contact model"))
    d = L3LLM(client=fc, cache_dir=tmp_path).decide([rec()], CRIT)[0]
    assert d.route == "HUMAN" and d.flags == ["llm_no_verbatim_criteria"]


def test_verbatim_criteria_selected_by_record_review_id(tmp_path):
    r = rec()
    r.review_id = "another"
    d = one(FakeClient(reply()), tmp_path, r=r)
    assert d.route == "HUMAN" and d.flags == ["llm_no_verbatim_criteria"]


def test_rule_quote_cannot_come_from_structured_criteria(tmp_path):
    d = one(FakeClient(reply(rule_quote="randomised controlled trial")), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_rule_quote_not_found"]


def test_every_violation_requires_verified_rule_quote(tmp_path):
    data = json.loads(reply(population=("violates", "adults with type 2 diabetes")))
    data["criteria"]["population"]["rule_quote"] = "Exclude children."
    d = one(FakeClient(json.dumps(data)), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_rule_quote_not_found"]


def test_rule_quote_normalises_nfc_and_whitespace(tmp_path):
    text = "Exclude\u00a0observational e\u0301tudes."
    quote = " Exclude observational \u00e9tudes. "
    d = one(FakeClient(reply(rule_quote=quote)), tmp_path, verbatim_criteria={"rv": text})
    assert d.route == "EXCLUDE"


@pytest.mark.parametrize("source,quote", [
    ("retrospective cohort study", '"retrospective cohort study"'),
    ("retrospective cohort study", "retrospective cohort study."),
    ("A non\u2013randomised study", "A non-randomised study"),
    ("An \ufb01 observational study", "An fi observational study"),
    ("retrospective cohort study of adults", "retrospective cohort ... study of adults"),
])
@pytest.mark.parametrize("field", ["abstract_quote", "rule_quote"])
def test_quotes_reject_changes_beyond_nfc_and_whitespace(source, quote, field, tmp_path):
    data = json.loads(reply())
    data["criteria"]["design"][field] = quote
    r = rec(abstract=source) if field == "abstract_quote" else rec()
    mapping = {"rv": source} if field == "rule_quote" else VERBATIM
    d = one(FakeClient(json.dumps(data)), tmp_path, r=r, verbatim_criteria=mapping)
    flag = "llm_quote_not_found" if field == "abstract_quote" else "llm_rule_quote_not_found"
    assert d.route == "HUMAN" and d.flags == [flag]


@pytest.mark.parametrize("field", ["abstract_quote", "rule_quote"])
@pytest.mark.parametrize("length,route", [(11, "HUMAN"), (12, "EXCLUDE")])
def test_minimum_quote_length_for_both_quotes(field, length, route, tmp_path):
    text = "abcdefghijkl"
    data = json.loads(reply())
    data["criteria"]["design"][field] = text[:length]
    r = rec(abstract=text) if field == "abstract_quote" else rec()
    mapping = {"rv": text} if field == "rule_quote" else VERBATIM
    d = one(FakeClient(json.dumps(data)), tmp_path, r=r, verbatim_criteria=mapping)
    assert d.route == route
    if route == "HUMAN":
        assert d.flags == ["llm_quote_too_short"]


def test_request_schema_and_verbatim_text(tmp_path):
    fc = FakeClient(reply())
    verbatim = "\n" + RULE + "\t\n"
    one(fc, tmp_path, verbatim_criteria={"rv": verbatim})
    request = fc.requests[0]
    assert f"VERBATIM REVIEW CRITERIA\n{verbatim}\n\nRECORD" in request["messages"][1]["content"]
    for schema in request["format"]["properties"]["criteria"]["properties"].values():
        assert schema["required"] == ["assessment", "abstract_quote", "rule_quote"]


def test_verbatim_criteria_change_invalidates_cache(tmp_path):
    fc = FakeClient(reply())
    assert one(fc, tmp_path).route == "EXCLUDE"
    d = one(fc, tmp_path, verbatim_criteria={"rv": "Exclude case reports."})
    assert len(fc.requests) == 2
    assert d.route == "HUMAN" and d.flags == ["llm_rule_quote_not_found"]


def test_load_verbatim_criteria_preserves_all_sections(tmp_path):
    rows = [
        {"review_id": "rv", "section": "design", "text": RULE, "source_url": "https://example.org"},
        {"review_id": "other", "section": "design", "text": "Other criteria.", "source_url": ""},
        {"review_id": "rv", "section": "population", "text": " Adults\u00a0only.\n", "source_url": ""},
    ]
    path = tmp_path / "criteria_verbatim.jsonl"
    path.write_text("\n\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    mapping = load_verbatim_criteria(path)
    assert mapping == {"rv": RULE + "\n Adults\u00a0only.\n", "other": "Other criteria."}
    assert one(FakeClient(reply()), tmp_path, verbatim_criteria=mapping).route == "EXCLUDE"


def test_prompt_labels_are_not_abstract_evidence(tmp_path):
    d = one(FakeClient(reply(design=("violates", "TITLE: Metformin in primary care"))), tmp_path)
    assert d.route == "HUMAN" and d.flags == ["llm_quote_not_found"]
