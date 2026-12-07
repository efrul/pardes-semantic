"""The query model of one index for two models (joint_vectors.py): the two models' folders, as export_onnx.py writes
them, side by side in one (a/ and b/, each with its own pardes-model.json), with the index's projection and a
manifest of its own, format 2. The query is embedded by each model (its prefix, its tokenizer, its truncation), each
vector normalized, the two joined with the square roots of the weights (half each: the mean of the cosines), projected
by projection.f32 and normalized: as joint_vectors.py made the index. A part of Hebrew alone (BEREL: hebrewOnly) is
left out of a query without a Hebrew letter, its vector then zeros. Its id is the index's (joint-info.json), as the
app requires of a pack.

Its licence is the one the project releases its models under (pardes_semantic/bases.py's OURS), written in its
manifest and in each part's, with its text. Its credit is its parts' bases' (CC BY 4.0 for Dicta's model, Apache 2.0
for BEREL), with this repository's NOTICE.md, which has to credit every base, and the text of a base's licence that
asks to travel with the model (LICENSE-Apache-2.0.txt).

    python joint_model.py --a model-tuned-embed --b model-tuned-embedb --vectors vectors-joint --out build/model-joint

eval-pool/pack_ranks.py ranks with it as with a model of one part.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from pardes_semantic.bases import BASES, DICTA, LICENSES, OURS, RELEASED, credit

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="the first model's folder (tune14's export)")
    ap.add_argument("--b", type=Path, required=True, help="the second model's folder (BEREL's export)")
    ap.add_argument("--vectors", type=Path, required=True, help="joint_vectors.py's output: projection.f32, joint-info")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    joint = json.loads((args.vectors / "joint-info.json").read_text("utf-8"))
    specs = [json.loads((folder / "pardes-model.json").read_text("utf-8")) for folder in (args.a, args.b)]
    if specs[0]["cleaner"] != specs[1]["cleaner"]:
        raise SystemExit(f"the two models clean otherwise: {specs[0]['cleaner']}, {specs[1]['cleaner']}")
    if joint["joined"] != specs[0]["dimension"] + specs[1]["dimension"]:
        raise SystemExit(f"the projection takes {joint['joined']} dimensions, the models give "
                         f"{specs[0]['dimension']} + {specs[1]['dimension']}")
    bases = [spec.get("baseModel") or DICTA for spec in specs]
    for base in bases:
        if base not in BASES:
            raise SystemExit(f"{base} has no checked licence: TRAINING_PLAN.md, NOTICE.md and pardes_semantic/bases.py")
    notice = (HERE / "NOTICE.md").read_text("utf-8")
    for base in bases:
        if f"huggingface.co/{base}" not in notice:
            raise SystemExit(f"NOTICE.md does not credit {base}")
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    for name, folder, spec, base in (("a", args.a, specs[0], bases[0]), ("b", args.b, specs[1], bases[1])):
        shutil.copytree(folder, args.out / name)
        # A part exported before 2026-12-07 names its base's licence, or "the base model's own": released from here,
        # it is under the project's, after its base's credit as here
        attribution = spec["attribution"].split("; ", 1)
        spec["license"] = OURS["spdx"]
        spec["attribution"] = "; ".join([credit(base)] + [made.removesuffix(RELEASED) + RELEASED
                                                          for made in attribution[1:]])
        (args.out / name / "pardes-model.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", "utf-8")
        (args.out / name / "NOTICE.md").unlink(missing_ok=True)       # one NOTICE.md, this repository's, beside both
    shutil.copy2(args.vectors / "projection.f32", args.out / "projection.f32")
    a, b = specs
    manifest = {
        "format": 2,
        "id": joint["model"],
        "parts": ["a", "b"],
        "weights": joint["weights"],
        # A part of Hebrew alone is left out of a query without a Hebrew letter (pardes_semantic/bases.py)
        "hebrewOnly": [BASES[base]["hebrew_only"] for base in bases],
        "projection": "projection.f32",
        "projectionShape": [joint["dimension"], joint["joined"]],
        "projectionSha256": hashlib.sha256((args.out / "projection.f32").read_bytes()).hexdigest(),
        "dimension": joint["dimension"],
        "normalized": True,
        "cleaner": a["cleaner"],
        "documentPrefix": a["documentPrefix"],
        "hybridDenseWeight": a.get("hybridDenseWeight", 1.0),
        "license": OURS["spdx"],
        "attribution": "; ".join(credit(base) for base in dict.fromkeys(bases))
                       + "; fine-tuned on the library's links, converted to ONNX and quantized to int8, and the two "
                         f"models' vectors joined and projected to {joint['dimension']} dimensions by Pardes" + RELEASED,
    }
    (args.out / "pardes-model.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", "utf-8")
    shutil.copy2(HERE / "NOTICE.md", args.out / "NOTICE.md")
    for base in dict.fromkeys(bases):
        if BASES[base]["copy"]:
            shutil.copy2(LICENSES / BASES[base]["copy"], args.out / f"LICENSE-{BASES[base]['copy']}")
    shutil.copy2(LICENSES / OURS["copy"], args.out / f"LICENSE-{OURS['copy']}")
    print(f"{manifest['id']}: {a['id']} and {b['id']}, {manifest['projectionShape']} -> {args.out}")


if __name__ == "__main__":
    main()
