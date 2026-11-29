"""The query model of one index for two models (joint_vectors.py): the two models' folders, as export_onnx.py writes
them, side by side in one (a/ and b/, each with its own pardes-model.json), with the index's projection and a
manifest of its own, format 2. The query is embedded by each model (its prefix, its tokenizer, its truncation), each
vector normalized, the two joined with the square roots of the weights (half each: the mean of the cosines), projected
by projection.f32 and normalized: as joint_vectors.py made the index. Its id is the index's (joint-info.json), as the
app requires of a pack.

    python joint_model.py --a model-tuned-embed --b model-tuned-embedb --vectors vectors-joint --out build/model-joint

eval-pool/pack_ranks.py ranks with it as with a model of one part.
"""

import argparse
import json
import shutil
from pathlib import Path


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
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    for name, folder in (("a", args.a), ("b", args.b)):
        shutil.copytree(folder, args.out / name)
    shutil.copy2(args.vectors / "projection.f32", args.out / "projection.f32")
    a, b = specs
    manifest = {
        "format": 2,
        "id": joint["model"],
        "parts": ["a", "b"],
        "weights": joint["weights"],
        "projection": "projection.f32",
        "projectionShape": [joint["dimension"], joint["joined"]],
        "projectionSha256": joint["projectionSha256"],
        "dimension": joint["dimension"],
        "normalized": True,
        "cleaner": a["cleaner"],
        "documentPrefix": a["documentPrefix"],
        "hybridDenseWeight": a.get("hybridDenseWeight", 1.0),
        "license": " and ".join(dict.fromkeys(spec["license"] for spec in specs)),
        "attribution": "; ".join(spec["attribution"] for spec in specs),
    }
    (args.out / "pardes-model.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", "utf-8")
    notices = [(folder / "NOTICE.md").read_text("utf-8") for folder in (args.a, args.b) if (folder / "NOTICE.md").exists()]
    (args.out / "NOTICE.md").write_text("\n\n".join(notices), "utf-8")
    print(f"{manifest['id']}: {a['id']} and {b['id']}, {manifest['projectionShape']} -> {args.out}")


if __name__ == "__main__":
    main()
