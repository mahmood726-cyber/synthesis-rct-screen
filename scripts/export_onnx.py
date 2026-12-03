"""Export raw cross-encoder probabilities and verify float and dynamic-int8 ONNX.

Calibration/ensemble routing stays in L2CrossEncoder; these files contain one
model's raw sigmoid probability. Verification inputs must be caller-supplied.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srs.models.crossenc import CrossEncoder, relevance_logits, TEMPLATE_VERSION


class ProbabilityGraph(torch.nn.Module):
    def __init__(self, model, input_names):
        super().__init__()
        self.encoder = model
        self.input_names = input_names

    def forward(self, *inputs):
        logits = self.encoder(**dict(zip(self.input_names, inputs))).logits
        # Shape checks live outside the traced graph; class count is model-static.
        binary = logits[:, 0] if self.encoder.config.num_labels == 1 else logits[:, 1] - logits[:, 0]
        return torch.sigmoid(binary)


def export_and_verify(encoder: CrossEncoder, pairs, output_dir, *, float_tolerance=1e-5,
                      int8_tolerance=0.02, num_threads=1):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    if len(pairs) < 2:
        raise ValueError("provide at least two verification pairs")
    if num_threads < 1:
        raise ValueError("num_threads must be positive")
    if any(not math.isfinite(t) or t < 0 for t in (float_tolerance, int8_tolerance)):
        raise ValueError("verification tolerances must be finite and nonnegative")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    floating, quantized = output / "model.onnx", output / "model.int8.onnx"
    if any(p.exists() for p in (floating, quantized, output / "onnx_report.json")):
        raise FileExistsError("export directory already contains model/report files")
    inputs = encoder.encode_pairs(pairs[:2])
    names = list(inputs)
    wrapper = ProbabilityGraph(encoder.model, names)
    was_training = encoder.model.training
    encoder.model.eval()
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper, tuple(inputs.values()), str(floating), input_names=names,
                output_names=["probabilities"], opset_version=17, dynamo=False,
                dynamic_axes={**{n: {0: "batch", 1: "sequence"} for n in names},
                              "probabilities": {0: "batch"}},
                do_constant_folding=True,
            )
        onnx.checker.check_model(str(floating))
        prepared = output / "model.prepared.onnx"
        quant_pre_process(str(floating), str(prepared), skip_symbolic_shape=True)
        quantize_dynamic(str(prepared), str(quantized), weight_type=QuantType.QInt8,
                         per_channel=True, reduce_range=True,
                         op_types_to_quantize=["MatMul", "Gemm"],
                         extra_options={"MatMulConstBOnly": True})
        prepared.unlink()
        onnx.checker.check_model(str(quantized))
        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        sessions = {"float": ort.InferenceSession(str(floating), sess_options=options,
                                                 providers=["CPUExecutionProvider"]),
                    "int8": ort.InferenceSession(str(quantized), sess_options=options,
                                                providers=["CPUExecutionProvider"])}
        differences = {"float": 0.0, "int8": 0.0}
        shapes = []
        # Different batch sizes and sequence lengths exercise the dynamic axes.
        batches = [[p] for p in pairs] + [pairs]
        for batch in batches:
            x = encoder.encode_pairs(batch)
            with torch.inference_mode():
                reference = relevance_logits(encoder.model(**x).logits).sigmoid().numpy()
            shapes.append(list(x["input_ids"].shape))
            for kind, session in sessions.items():
                feed = {i.name: x[i.name].numpy() for i in session.get_inputs()}
                actual = session.run(["probabilities"], feed)[0]
                if actual.shape != reference.shape or not np.isfinite(actual).all():
                    raise ValueError(f"invalid {kind} ONNX probabilities")
                if ((actual < 0) | (actual > 1)).any():
                    raise ValueError("ONNX probability out of range")
                differences[kind] = max(differences[kind], float(np.max(np.abs(actual - reference))))
    finally:
        encoder.model.train(was_training)
    report = {
        "model": encoder.version, "template_version": TEMPLATE_VERSION,
        "max_length": encoder.max_length, "output": "uncalibrated P(relevant)",
        "verification_pairs": len(pairs), "verified_shapes": shapes, "num_threads": num_threads,
        "float_size_bytes": floating.stat().st_size,
        "int8_size_bytes": quantized.stat().st_size,
        "float_max_absolute_difference": differences["float"],
        "int8_max_absolute_difference": differences["int8"],
        "float_tolerance": float_tolerance, "int8_tolerance": int8_tolerance,
        "verified": differences["float"] <= float_tolerance and differences["int8"] <= int8_tolerance,
    }
    (output / "onnx_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    encoder.tokenizer.save_pretrained(output / "tokenizer")
    if not report["verified"]:
        raise ValueError(f"ONNX parity exceeds tolerance: {differences}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pairs", required=True, help="training-schema JSONL used only for parity checks")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--float-tolerance", type=float, default=1e-5)
    parser.add_argument("--int8-tolerance", type=float, default=0.02)
    args = parser.parse_args(argv)
    if args.limit < 2:
        parser.error("--limit must be at least 2")
    from scripts.train_crossenc import read_pairs
    examples = read_pairs(args.pairs)[:args.limit]
    encoder = CrossEncoder(args.checkpoint, local_files_only=True, num_threads=args.num_threads)
    report = export_and_verify(encoder, [(p.criteria, p.record) for p in examples], args.out,
                               float_tolerance=args.float_tolerance, int8_tolerance=args.int8_tolerance,
                               num_threads=args.num_threads)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
