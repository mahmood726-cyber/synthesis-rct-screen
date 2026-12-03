"""Offline engineering checks. All records/models here are explicitly synthetic."""
from dataclasses import asdict, replace
import json

import numpy as np
import pytest
import torch
from transformers import AutoModelForSequenceClassification, BertConfig, BertTokenizerFast

from scripts.train_crossenc import (
    Pair, TrainConfig, binary_loss, read_pairs, recall_report, split_pairs, train_crossencoder,
)
from srs.layers.base import check_contract
from srs.layers.l2_crossenc import L2CrossEncoder
from srs.models.crossenc import CrossEncoder, criteria_text, relevance_logits
from srs.records import Criteria, Record


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ":", "."]
    vocab += "question population intervention comparator outcomes design other title abstract rct adults children drug placebo death trial relevant unrelated benefit harm asthma diabetes source".split()
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)
    torch.manual_seed(13)
    torch.set_num_threads(1)
    config = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                        num_attention_heads=4, intermediate_size=64, num_labels=1,
                        max_position_embeddings=512, hidden_dropout_prob=0.0,
                        attention_probs_dropout_prob=0.0, pad_token_id=0)
    model = AutoModelForSequenceClassification.from_config(config, attn_implementation="eager")
    return CrossEncoder(model=model, tokenizer=tokenizer, num_threads=1)


def examples(review="synthetic:review"):
    criteria = Criteria(review, question="drug benefit", population="adults",
                        intervention="drug", comparator="placebo", outcomes="death")
    records = [Record(review, f"synthetic-{i}", title="relevant trial" if i < 6 else "unrelated trial",
                      abstract="drug benefit adults" if i < 6 else "diabetes harm children")
               for i in range(8)]
    return criteria, records


def test_scoring_shape_range_cpu_and_roundtrip(tiny, tmp_path):
    criteria, records = examples()
    scores = tiny.score(criteria, records)
    assert scores.shape == (8,) and np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    assert next(tiny.model.parameters()).device.type == "cpu"
    assert tiny.score(criteria, []).shape == (0,)
    tiny.save(tmp_path / "saved")
    loaded = CrossEncoder(tmp_path / "saved", local_files_only=True)
    np.testing.assert_allclose(scores, loaded.score(criteria, records), atol=1e-6)


def test_template_and_only_abstract_truncation(tiny):
    criteria, records = examples()
    criteria.other = "asthma " * 70
    record = replace(records[0], title="trial " * 30, abstract="benefit " * 1000)
    encoded = tiny.encode_pair(criteria, record)
    tok = tiny.tokenizer
    ids = encoded["input_ids"]
    first = tok.encode(criteria_text(criteria), add_special_tokens=False)
    title = tok.encode(f"Title: {record.title}\nAbstract:", add_special_tokens=False)
    assert len(ids) == 384
    assert ids[1:1 + len(first)] == first
    assert ids[1 + len(first)] == tok.sep_token_id
    assert ids[2 + len(first):2 + len(first) + len(title)] == title
    assert criteria_text(criteria).splitlines()[0] == "Question: drug benefit"
    assert "synthetic:review" not in criteria_text(criteria)
    with pytest.raises(ValueError, match="refusing truncation"):
        tiny.encode_pair(replace(criteria, other="adults " * 500), record)
    with pytest.raises(ValueError, match="refusing truncation"):
        tiny.encode_pair(criteria, replace(record, title="trial " * 500))


def test_two_class_logit_semantics():
    logits = torch.tensor([[1.0, 3.0], [2.0, -1.0]])
    torch.testing.assert_close(relevance_logits(logits).sigmoid(), logits.softmax(-1)[:, 1])
    with pytest.raises(ValueError):
        relevance_logits(torch.zeros(2, 3))


def test_saved_two_class_head_and_tokenization_policy(tiny, tmp_path):
    config = tiny.model.config
    config.num_labels = 2
    model = AutoModelForSequenceClassification.from_config(config, attn_implementation="eager")
    encoder = CrossEncoder(model=model, tokenizer=tiny.tokenizer, max_length=128)
    c, records = examples()
    encoder.save(tmp_path / "binary")
    loaded = CrossEncoder(tmp_path / "binary", local_files_only=True)
    assert loaded.model.config.num_labels == 2 and loaded.max_length == 128
    np.testing.assert_allclose(encoder.score(c, records), loaded.score(c, records), atol=1e-6)
    with pytest.raises(ValueError, match="saved tokenization"):
        CrossEncoder(tmp_path / "binary", max_length=384, local_files_only=True)


class FixedModel:
    version = "synthetic-fixed"

    def __init__(self, offset=0):
        self.offset = offset

    def score(self, criteria, records):
        return np.array([0.8 if "relevant" == r.title.split()[0] else 0.1 for r in records]) + self.offset


@pytest.mark.parametrize("calibration", ["isotonic", "platt"])
@pytest.mark.parametrize("aggregation,n_models", [("mean", 1), ("mean", 2), ("max", 3)])
def test_layer_calibration_contract(calibration, aggregation, n_models):
    criteria, records = examples()
    models = [FixedModel(i * 0.03) for i in range(n_models)]
    layer = L2CrossEncoder(models, threshold=0.5, aggregation=aggregation, calibration=calibration)
    layer.fit_calibration([(criteria, r) for r in records], [1] * 6 + [0] * 2,
                          training_review_ids=["synthetic:training-only"])
    test_criteria, test_records = examples("synthetic:unseen")
    test_records += [Record(test_criteria.review_id, "missing"),
                     Record(test_criteria.review_id, "blank", abstract=" \n")]
    decisions = layer.decide(test_records, test_criteria)
    check_contract(test_records, decisions, "L2_pico")
    assert all(d.route == "HUMAN" and d.score > 0.5 for d in decisions[:6])
    assert all(d.route == "EXCLUDE" and d.score < 0.5 for d in decisions[6:8])
    assert all(d.route == "HUMAN" and "missing_abstract" in d.flags for d in decisions[8:])
    raw = layer._raw(criteria, records)
    expected = 0.8 + (0.03 * (n_models - 1) / 2 if aggregation == "mean" else 0.03 * (n_models - 1))
    assert raw[0] == pytest.approx(expected)


def test_real_tiny_model_layer_contract(tiny):
    c, records = examples()
    layer = L2CrossEncoder([tiny, tiny], threshold=0.5)
    layer.fit_calibration([(c, r) for r in records], [1] * 6 + [0] * 2)
    decisions = layer.decide(records, c)
    check_contract(records, decisions, layer.name)
    assert all(0 <= d.score <= 1 for d in decisions)


@pytest.mark.parametrize("bad", ["exception", "nan", "shape", "range"])
def test_layer_errors_fail_closed(bad):
    c, records = examples()
    model = FixedModel()
    layer = L2CrossEncoder(model, threshold=0.5)
    layer.fit_calibration([(c, r) for r in records], [1] * 6 + [0] * 2)
    def broken(criteria, recs):
        if bad == "exception":
            raise RuntimeError("synthetic error")
        return np.full(len(recs) + (bad == "shape"), np.nan if bad == "nan" else 2.0 if bad == "range" else 0.5)
    model.score = broken
    records.append(Record(c.review_id, "missing"))
    decisions = layer.decide(records, c)
    check_contract(records, decisions, layer.name)
    assert all(d.route == "HUMAN" and "layer_error" in d.flags for d in decisions[:-1])
    assert decisions[-1].flags == ["missing_abstract"]


def test_layer_uncalibrated_wrong_review_and_failed_refit():
    c, records = examples()
    layer = L2CrossEncoder(FixedModel(), threshold=0.5)
    assert all("layer_error" in d.flags for d in layer.decide(records, c))
    layer.fit_calibration([(c, r) for r in records], [1] * 6 + [0] * 2)
    assert all("layer_error" in d.flags for d in layer.decide(records, replace(c, review_id="wrong")))
    with pytest.raises(ValueError, match="overlap"):
        layer.fit_calibration([(c, r) for r in records], [1] * 6 + [0] * 2,
                              training_review_ids=[c.review_id])
    assert layer.calibrator is None
    with pytest.raises(ValueError, match="both classes"):
        layer.fit_calibration([(c, r) for r in records], [1] * 8)


def test_threshold_equality_and_none_are_human():
    c, records = examples()
    layer = L2CrossEncoder(FixedModel(), threshold=0.0)
    layer.fit_calibration([(c, r) for r in records], [1] * 6 + [0] * 2)
    assert all(d.route == "HUMAN" for d in layer.decide(records, c))
    layer.threshold = None
    assert all(d.route == "HUMAN" and "uncalibrated_threshold" in d.flags for d in layer.decide(records, c))


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), True])
def test_bad_threshold(threshold):
    with pytest.raises(ValueError):
        L2CrossEncoder(FixedModel(), threshold)


def write_training_data(tmp_path):
    c, records = examples("synthetic:train")
    pairs = [Pair(c.review_id, c, r, int(i < 6)) for i, r in enumerate(records)]
    vc, vr = examples("synthetic:validation")
    pairs += [Pair(vc.review_id, vc, r, int(i < 6)) for i, r in enumerate(vr)]
    pairs_path, splits_path = tmp_path / "pairs.jsonl", tmp_path / "split.json"
    pairs_path.write_text("".join(json.dumps(asdict(p)) + "\n" for p in pairs), encoding="utf-8")
    splits_path.write_text(json.dumps({"train": [c.review_id], "validation": [vc.review_id]}), encoding="utf-8")
    return pairs_path, splits_path


def test_two_steps_reduce_loss_and_resume_exactly(tiny, tmp_path):
    files = write_training_data(tmp_path)
    tiny.save(tmp_path / "initial")
    config = TrainConfig(max_steps=2, batch_size=4, grad_accumulation=2,
                         learning_rate=0.01, pos_weight=1.0, weight_decay=0,
                         num_threads=1, checkpoint_every=1, validate_every=1)
    full, report = train_crossencoder(tiny, *files, tmp_path / "full", config, log=lambda _: None)
    assert report["steps"] == 2 and report["final_train_loss"] < report["initial_train_loss"]
    assert report["validation"]["pooled_recall"] >= 0.99
    assert report["validation"]["per_review"]["synthetic:validation"]["n_positive"] == 6
    assert not set(report["train_reviews"]) & set(report["validation_reviews"])
    initial = CrossEncoder(tmp_path / "initial", local_files_only=True)
    _, first = train_crossencoder(initial, *files, tmp_path / "resumed", replace(config, max_steps=1), log=lambda _: None)
    resumed, second = train_crossencoder(initial, *files, tmp_path / "resumed", config,
                                         resume=tmp_path / "resumed" / "checkpoint-1", log=lambda _: None)
    assert first["steps"] == 1 and second["steps"] == 2
    for name, parameter in full.model.state_dict().items():
        torch.testing.assert_close(parameter, resumed.model.state_dict()[name], rtol=0, atol=0)
    assert report["final_train_loss"] == second["final_train_loss"]
    with pytest.raises(ValueError, match="changed"):
        train_crossencoder(initial, *files, tmp_path / "bad-resume", replace(config, seed=99),
                           resume=tmp_path / "resumed" / "checkpoint-1", log=lambda _: None)


def test_focal_weighted_bce_and_partial_accumulation(tiny, tmp_path):
    logits = torch.tensor([0., 0.], requires_grad=True)
    labels = torch.tensor([0., 1.])
    bce = binary_loss(logits, labels, pos_weight=3.)
    focal = binary_loss(logits, labels, kind="focal", pos_weight=3., gamma=2.)
    torch.testing.assert_close(bce, torch.tensor([np.log(2), 3 * np.log(2)], dtype=torch.float32))
    torch.testing.assert_close(focal, bce / 4)
    focal.mean().backward()
    assert torch.isfinite(logits.grad).all()
    files = write_training_data(tmp_path)
    _, report = train_crossencoder(tiny, *files, tmp_path / "focal", TrainConfig(
        max_steps=2, batch_size=3, grad_accumulation=2, loss="focal", num_threads=1), log=lambda _: None)
    assert np.isfinite(report["final_train_loss"])
    assert report["pos_weight"] == pytest.approx(2 / 6)


def test_resume_restores_dropout_rng_and_rejects_changed_data(tiny, tmp_path):
    files = write_training_data(tmp_path)
    tiny.model.config.hidden_dropout_prob = 0.2
    tiny.model.config.attention_probs_dropout_prob = 0.2
    for module in tiny.model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.2
    tiny.save(tmp_path / "initial")
    config = TrainConfig(max_steps=2, batch_size=3, grad_accumulation=2,
                         checkpoint_every=1, num_threads=1)
    full, _ = train_crossencoder(tiny, *files, tmp_path / "full", config, log=lambda _: None)
    initial = CrossEncoder(tmp_path / "initial", local_files_only=True)
    resumed, _ = train_crossencoder(initial, *files, tmp_path / "continued", config,
                                    resume=tmp_path / "full" / "checkpoint-1", log=lambda _: None)
    for name, parameter in full.model.state_dict().items():
        torch.testing.assert_close(parameter, resumed.model.state_dict()[name], atol=0, rtol=0)
    text = files[0].read_text(encoding="utf-8")
    files[0].write_text(text.replace("drug benefit adults", "drug harm adults"), encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        train_crossencoder(initial, *files, tmp_path / "bad", config,
                           resume=tmp_path / "full" / "checkpoint-1", log=lambda _: None)


def test_training_cli_local_checkpoint(tiny, tmp_path, capsys):
    from scripts.train_crossenc import main
    files = write_training_data(tmp_path)
    tiny.save(tmp_path / "initial")
    assert main(["--pairs", str(files[0]), "--split", str(files[1]),
                 "--checkpoint", str(tmp_path / "initial"), "--out", str(tmp_path / "cli"),
                 "--max-steps", "2", "--batch-size", "8", "--num-threads", "1",
                 "--checkpoint-every", "1", "--validate-every", "1", "--local-files-only"]) == 0
    report = json.loads((tmp_path / "cli" / "training_report.json").read_text(encoding="utf-8"))
    assert report["steps"] == 2
    assert '"per_review"' in capsys.readouterr().out


def test_review_split_rejects_overlap_and_reserved_data(tmp_path):
    files = write_training_data(tmp_path)
    pairs = read_pairs(files[0])
    files[1].write_text(json.dumps({"train": ["synthetic:train"],
                                   "validation": ["synthetic:train", "synthetic:validation"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        split_pairs(pairs, files[1])
    files[1].write_text(json.dumps({"train": ["synthetic:train"], "validation": [],
                                   "test": ["synthetic:validation"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="test reviews"):
        split_pairs(pairs, files[1])


def test_split_rejects_shared_trial_identifier(tmp_path):
    files = write_training_data(tmp_path)
    pairs = read_pairs(files[0])
    # Synthetic identifier strings, explicitly not purported real source records.
    pairs[0].record.doi = "https://doi.org/synthetic/trial-a"
    pairs[-1].record.doi = "DOI:synthetic/TRIAL-A"
    with pytest.raises(ValueError, match="shared trial"):
        split_pairs(pairs, files[1])


def test_input_schema_rejects_conflicting_review_and_labels(tmp_path):
    files = write_training_data(tmp_path)
    row = json.loads(files[0].read_text(encoding="utf-8").splitlines()[0])
    row["record"]["review_id"] = "wrong"
    files[0].write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="agree"):
        read_pairs(files[0])
    row["record"]["review_id"] = row["review_id"]
    row["label"] = True
    files[0].write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="integer"):
        read_pairs(files[0])


def test_recall_threshold_ties_and_zero_positive_review():
    c, records = examples()
    pairs = [Pair(c.review_id, c, records[0], 1) for _ in range(100)]
    negative = Pair("synthetic:negative-only", replace(c, review_id="synthetic:negative-only"),
                    replace(records[1], review_id="synthetic:negative-only"), 0)
    report = recall_report(pairs + [negative], [0.1] + [0.5] * 99 + [0.9])
    assert report["threshold"] == 0.5 and report["pooled_recall"] == 0.99
    assert report["per_review"][c.review_id]["misses"] == 1
    assert report["per_review"]["synthetic:negative-only"]["recall"] is None
    assert recall_report(pairs, [0.5] * 100)["pooled_recall"] == 1.0


def test_onnx_roundtrip(tiny, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from scripts.export_onnx import export_and_verify
    c, records = examples()
    records[1].abstract = "benefit " * 600
    report = export_and_verify(tiny, [(c, r) for r in records[:3]], tmp_path / "onnx")
    assert report["verified"]
    assert report["float_max_absolute_difference"] <= 1e-5
    assert report["int8_max_absolute_difference"] <= 0.02
    assert [3, 384] in report["verified_shapes"]
    assert report["int8_size_bytes"] < report["float_size_bytes"]
    import onnx
    graph = onnx.load(tmp_path / "onnx" / "model.int8.onnx")
    assert any(node.op_type in ("MatMulInteger", "DynamicQuantizeLinear") for node in graph.graph.node)


def test_pair_encoding_matches_tokenizer_call_when_untruncated(tiny):
    """The explicit [CLS] a [SEP] b [SEP] layout must equal the tokenizer's own pair
    encoding when nothing is truncated (guards the transformers-5 prepare_for_model removal)."""
    criteria, records = examples()
    r = records[0]
    enc = tiny.encode_pair(criteria, r)
    ref = tiny.tokenizer(criteria_text(criteria), f"Title: {r.title}\nAbstract: {r.abstract}")
    assert enc["input_ids"] == ref["input_ids"]
    assert enc["token_type_ids"] == ref["token_type_ids"]
    assert enc["attention_mask"] == ref["attention_mask"]


def test_mean_logit_uncalibrated_matches_ensemble_rule():
    """The validated ensemble rule (scripts/ensemble_val.py): sigmoid(mean member logit), raw."""
    import math

    class P:
        version = "synthetic-p"

        def __init__(self, p):
            self.p = p

        def score(self, criteria, records):
            return np.full(len(records), self.p)

    criteria, records = examples()
    layer = L2CrossEncoder([P(0.9), P(0.2)], threshold=0.5, aggregation="mean_logit", calibration="none")
    want = 1 / (1 + math.exp(-(math.log(9) + math.log(0.25)) / 2))
    assert layer.score(criteria, records[:2]) == pytest.approx([want, want])
    assert all(d.route == ("EXCLUDE" if want < 0.5 else "HUMAN") for d in layer.decide(records, criteria))
    with pytest.raises(ValueError, match="nothing to fit"):
        layer.fit_calibration([(criteria, r) for r in records], [1] * 6 + [0] * 2)
