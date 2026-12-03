"""Which pipeline configuration the UI runs, and how a run records it.

The UI runs srs.pipeline with the same frozen-gate inputs as the CLI
(--l1-weights + --l1-threshold for Gate 1 / DEVIATIONS D3; --l2-config for Gate 2 / D4),
going through srs.pipeline.frozen_thresholds and srs.pipeline.load_l1 / load_l2_config,
never through hardcoded defaults.

One rule differs from the pipeline's default layer loader, deliberately: a gate the user
CONFIGURED that then fails to load is not skipped. It is replaced by a stand-in that routes
every record HUMAN (flag layer_error) with the load error as the reason, so a missing gate
can never remove a contradiction and let the remaining gates exclude on their own.

Every run records the configuration that produced its routes: paths, frozen thresholds,
combiner thresholds/bands, sha256 of the L2 config file and of the L1 weights directory,
each layer's load status, and a sha256 over all of it (config_sha256).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from srs.layers.base import fail_closed


@dataclass(frozen=True)
class PipelineSettings:
    l1_weights: str = ""                 # RobotSearch rct weights dir (Gate 1 model)
    l1_threshold: Optional[float] = None  # frozen D3 threshold; required with l1_weights
    l2_config: str = ""                  # frozen Gate 2 ensemble JSON (D4)
    search_rct_filtered: bool = False    # D3: Gate 1 off on RCT-filtered searches
    verbatim_criteria: str = ""          # local criteria_verbatim.jsonl for L3

    @property
    def configured(self) -> bool:
        return bool(self.l1_weights or self.l1_threshold is not None or self.l2_config
                    or self.search_rct_filtered or self.verbatim_criteria)

    def validate(self) -> "PipelineSettings":
        if self.l1_weights and self.l1_threshold is None:
            raise ValueError("--l1-weights needs --l1-threshold (the frozen D3 value)")
        if self.l1_threshold is not None:
            if not self.l1_weights:
                raise ValueError("--l1-threshold without --l1-weights would record a threshold no model uses")
            t = float(self.l1_threshold)
            if not (math.isfinite(t) and 0.0 <= t < 1.0):
                raise ValueError(f"--l1-threshold must be in [0, 1), got {self.l1_threshold!r}")
        for flag, path in (("--l1-weights", self.l1_weights), ("--l2-config", self.l2_config),
                           ("--verbatim-criteria", self.verbatim_criteria)):
            if path and not Path(path).exists():
                raise ValueError(f"{flag} {path} does not exist")
        if self.l2_config:
            from srs import pipeline
            pipeline.load_l2_config(self.l2_config)   # parses + checks floor <= threshold; loads no model
        return self


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dir(path) -> tuple[str, int]:
    """sha256 over (relative path, file sha256) of every file, sorted. -> (hex, n_files)."""
    root = Path(path)
    files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(root).as_posix() if root.is_dir() else p.name
        h.update(f"{rel}\0{sha256_file(p)}\n".encode("utf-8"))
    return h.hexdigest(), len(files)


def describe(settings: PipelineSettings, mod, *, hash_weights: bool = True) -> dict:
    """The configuration that will produce (or produced) the routes, with hashes."""
    out: dict = {"pipeline": "srs.pipeline", "l1_threshold": settings.l1_threshold,
                 "search_rct_filtered": bool(settings.search_rct_filtered),
                 "l1_weights": None, "l2_config": None, "verbatim_criteria": None}
    if settings.l1_weights:
        w = {"path": settings.l1_weights}
        if hash_weights:
            w["sha256"], w["n_files"] = sha256_dir(settings.l1_weights)
        out["l1_weights"] = w
    if settings.l2_config:
        spec = json.loads(Path(settings.l2_config).read_text(encoding="utf-8"))
        out["l2_config"] = {"path": settings.l2_config, "sha256": sha256_file(settings.l2_config),
                            "threshold_logit": spec.get("threshold_logit"),
                            "band_floor_logit": spec.get("band_floor_logit"),
                            "aggregation": spec.get("aggregation", "mean_logit"),
                            "members": list(spec.get("members", []))}
    if settings.verbatim_criteria:
        out["verbatim_criteria"] = {"path": settings.verbatim_criteria,
                                    "sha256": sha256_file(settings.verbatim_criteria)}
    extra = mod.frozen_thresholds(settings.l1_threshold, settings.l2_config)
    cfg = mod.PipelineConfig(**extra)
    out["combine"] = {"thresholds": dict(cfg.thresholds), "uncertainty_bands": dict(cfg.uncertainty_bands),
                      "l3_mode": cfg.l3_mode, "max_l3_records": cfg.max_l3_records,
                      "l2_overrides_l1_at": cfg.l2_overrides_l1_at}
    out["config_sha256"] = _canon_sha(out)
    return out


def _canon_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True, default=str).encode()).hexdigest()


def pipeline_config(settings: PipelineSettings, mod):
    extra = mod.frozen_thresholds(settings.l1_threshold, settings.l2_config)
    return mod.PipelineConfig(search_rct_filtered=settings.search_rct_filtered, l2_config=settings.l2_config,
                              verbatim_criteria=settings.verbatim_criteria, l1_weights=settings.l1_weights,
                              l1_threshold=settings.l1_threshold, **extra)


class FailedLayer:
    """Stand-in for a configured gate that did not load: every record HUMAN, with the reason."""

    def __init__(self, name: str, why: str):
        self.name = name
        self.why = f"{name} failed to load: {why}"[:250]
        self.model = f"UNAVAILABLE ({name} failed to load)"

    def decide(self, records, criteria):
        return [fail_closed(r, self.name, self.why, self.model) for r in records]


def build_l3(settings: PipelineSettings, mod):
    import importlib
    l3 = importlib.import_module("srs.layers.l3_llm")
    vc = settings.verbatim_criteria
    return l3.L3LLM(verbatim_criteria=l3.load_verbatim_criteria(vc) if vc else None)


def build_layers(settings: PipelineSettings, mod, config) -> tuple[list, list, list]:
    """-> (layers, status rows, warnings). Gate 1 always runs (rules-only without weights);
    Gate 2 only when configured; L3 as in the pipeline (skipped if unavailable)."""
    layers, status, warns = [], [], []

    def gate(name, build, configured):
        if not configured:
            status.append({"layer": name, "status": "not configured", "reason": "no --l2-config given"})
            return
        try:
            layer = build()
        except Exception as exc:  # noqa: BLE001 - a configured gate that fails is shown, never skipped
            why = f"{type(exc).__name__}: {exc}"
            layers.append(FailedLayer(name, why))
            status.append({"layer": name, "status": "failed", "reason": why[:300]})
            warns.append(f"{name} failed to load ({why[:200]}); every record is routed to a human")
            return
        layers.append(layer)
        status.append({"layer": name, "status": "loaded", "model": str(getattr(layer, "model", ""))})

    gate("L1_rct", lambda: mod.load_l1(config), True)
    gate("L2_pico", lambda: mod.load_l2_config(settings.l2_config)[0](), bool(settings.l2_config))
    try:
        l3 = build_l3(settings, mod)
        layers.append(l3)
        status.append({"layer": "L3_llm", "status": "loaded", "model": str(getattr(l3, "model", ""))})
    except Exception as exc:  # noqa: BLE001 - pipeline semantics: an absent L3 only removes extra checks
        status.append({"layer": "L3_llm", "status": "skipped", "reason": f"{type(exc).__name__}: {exc}"[:300]})
    return layers, status, warns


def flat_thresholds(desc: dict) -> dict:
    """Flat key -> value view for the AI-use declaration."""
    out = {"config_sha256": desc["config_sha256"], "pipeline": desc.get("pipeline", "")}
    for layer, t in sorted(desc["combine"]["thresholds"].items()):
        out[f"{layer} threshold"] = t
        out[f"{layer} uncertainty band"] = desc["combine"]["uncertainty_bands"].get(layer)
    out["l3_mode"] = desc["combine"]["l3_mode"]
    if desc.get("l1_weights"):
        out["l1_weights"] = desc["l1_weights"]["path"]
        if "sha256" in desc["l1_weights"]:
            out["l1_weights sha256"] = desc["l1_weights"]["sha256"]
    if desc.get("l2_config"):
        l2 = desc["l2_config"]
        out["l2_config"] = l2["path"]
        out["l2_config sha256"] = l2["sha256"]
        out["l2 threshold_logit"] = l2["threshold_logit"]
        out["l2 band_floor_logit"] = l2["band_floor_logit"]
    if desc.get("search_rct_filtered"):
        out["search_rct_filtered"] = True
    for s in desc.get("layers", []):
        out[f"{s['layer']} load"] = s["status"] + (f" ({s['reason']})" if s.get("reason") else "")
    return out


__all__ = ["PipelineSettings", "describe", "pipeline_config", "build_layers", "FailedLayer",
           "flat_thresholds", "sha256_file", "sha256_dir"]
