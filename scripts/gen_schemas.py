"""Regenerate schemas/*.schema.json from srs.records dataclasses."""
import json, typing
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dataclasses import fields, MISSING
from pathlib import Path
from srs.records import Record, Criteria, Decision, ROUTES, LAYERS

def jtype(t):
    s = str(t)
    if "list" in s: return {"type": "array", "items": {"type": "string"}}
    base = {"str": "string", "int": "integer", "float": "number"}
    for k, v in base.items():
        if k in s:
            return {"type": [v, "null"]} if "Optional" in s or "None" in s else {"type": v}
    return {}

out = Path(__file__).resolve().parents[1] / "schemas"
for cls, name in [(Record, "record"), (Criteria, "criteria"), (Decision, "decision")]:
    props, req = {}, []
    for f in fields(cls):
        props[f.name] = jtype(f.type)
        if f.default is MISSING and f.default_factory is MISSING: req.append(f.name)
    if name == "decision":
        props["route"]["enum"] = list(ROUTES); props["layer"]["enum"] = list(LAYERS)
    if name == "record": props["label"] = {"enum": [0, 1, None]}
    s = {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": cls.__name__,
         "description": (cls.__doc__ or "").strip() or f"Synthesis-RCT-Screen {name}; one JSON object per line.",
         "type": "object", "additionalProperties": False, "required": req, "properties": props}
    (out / f"{name}.schema.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8", newline="\n")
print("ok")
