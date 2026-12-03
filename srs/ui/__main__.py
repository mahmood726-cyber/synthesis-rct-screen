"""python -m srs.ui --project <folder> [--port 8765] [--fake-pipeline]
                    [--l1-weights DIR --l1-threshold T1] [--l2-config SPEC.json]
                    [--search-rct-filtered] [--verbatim-criteria FILE]

The gate options are the same as srs.pipeline's and go through its frozen_thresholds /
load_l1 / load_l2_config. Frozen Stage-0 configuration (DEVIATIONS D3 + D4):
    --l1-weights <RobotSearch rct weights dir> --l1-threshold 0.475
    --l2-config $SRS_DATA/runs/l2_ensemble_d4.json
"""
from __future__ import annotations

import argparse

from srs.ui.runconfig import PipelineSettings
from srs.ui.server import make_server


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Synthesis-RCT-Screen local adjudication UI (127.0.0.1 only)")
    ap.add_argument("--project", required=True, help="project folder (created if missing; reopening resumes)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--fake-pipeline", action="store_true",
                    help="DEMO ONLY: use a keyword stand-in instead of srs.pipeline (labelled FAKE in every log)")
    ap.add_argument("--l1-weights", default="", help="RobotSearch rct weights dir (Gate 1)")
    ap.add_argument("--l1-threshold", type=float, default=None, help="frozen D3 Gate 1 threshold")
    ap.add_argument("--l2-config", default="", help="frozen Gate 2 ensemble spec JSON (D4)")
    ap.add_argument("--search-rct-filtered", action="store_true",
                    help="the search already applied an RCT filter: Gate 1 does not run (D3)")
    ap.add_argument("--verbatim-criteria", default="", help="local criteria_verbatim.jsonl for L3")
    return ap


def settings_from_args(ap: argparse.ArgumentParser, a) -> PipelineSettings:
    if a.l1_weights and a.l1_threshold is None:
        ap.error("--l1-weights needs --l1-threshold (the frozen D3 value)")
    s = PipelineSettings(l1_weights=a.l1_weights, l1_threshold=a.l1_threshold, l2_config=a.l2_config,
                         search_rct_filtered=a.search_rct_filtered, verbatim_criteria=a.verbatim_criteria)
    if a.fake_pipeline and s.configured:
        ap.error("--fake-pipeline cannot be combined with real pipeline settings")
    return s


def main(argv=None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    settings = settings_from_args(ap, a)
    try:
        httpd = make_server(a.project, a.port, fake_pipeline=a.fake_pipeline, pipeline_settings=settings)
    except ValueError as e:
        ap.error(str(e))
    print(f"Synthesis-RCT-Screen UI: http://127.0.0.1:{httpd.server_address[1]}/  (project {a.project})")
    if a.fake_pipeline:
        print("WARNING: FAKE demo pipeline - not a screening model")
    else:
        pc = httpd.project.configured or {}
        print(f"Pipeline config sha256 (pre-run, weights hashed at run start): {pc.get('config_sha256')}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
