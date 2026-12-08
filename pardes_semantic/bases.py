"""The models Pardes's models start from, by their name on the Hub: what they are called, who made them, their licence,
and the text of the licence that travels with a model derived from them when the licence asks for a copy (Apache 2.0,
§4a: licenses/<copy> here, LICENSE-<copy> beside the model). release_model.py, export_onnx.py and joint_model.py read
it, and refuse a base it does not hold.

A model trained here names its base in its model card (sentence-transformers' base_model, when a stage starts from the
Hub: kaggle_run.py --start-hub) or in its pardes-model.json (baseModel). A new base gets its licence's line in
TRAINING_PLAN.md (רישוי) and its credit in NOTICE.md first, then its entry here.

hebrew_only: a model of Hebrew alone, left out of a joint model's query vector when the query has no Hebrew letter
(joint_model.py's hebrewOnly): BEREL's vector of an English search drew the joint one away from the lines, 0.6 of
tune14's first ten kept against 7.8 without it (eval-pool/results-joint.md).

OURS is the licence of what the project makes of a base and releases: a model trained here (fine-tuned, distilled),
its conversion to ONNX, its passage table, the library's vectors and index computed with it, and a pack of these.
Since 2026-12-07, the user's decision, that is CC BY-NC 4.0, for no commercial use: its text (licenses/<copy>) travels
as LICENSE-<copy>, and a manifest's attribution ends with RELEASED. The base keeps its own licence, and its credit and
its licence's text travel as before: CC BY 4.0 (section 3a4) and Apache 2.0 (section 4) let what is derived from them
be released under other terms. A base converted as it is (export_onnx.py without --source) is not the project's model,
and keeps its own.

What was released before that date (the models up to tuned-f65e398, packs 2 to 7) was released under its base's
licence. By the user's decision of EARLIER it is offered under OURS as well: an earlier model is issued again
(release_model.py --reissue, with relicense for an ONNX model's manifest), and an earlier pack's notes are written again
(efrul/Pardes's release_notes.py). A copy received under the earlier licence keeps it: neither CC BY 4.0 nor Apache 2.0
is taken back once given.
"""

from pathlib import Path

LICENSES = Path(__file__).resolve().parent.parent / "licenses"

DICTA = "dicta-il/neodictabert-bilingual-embed"
BEREL = "dicta-il/BEREL_3.0"

BASES = {
    DICTA: {"name": "neodictabert-bilingual-embed", "by": "Dicta: The Israel Center for Text Analysis",
            "spdx": "CC-BY-4.0", "licence": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/",
            "copy": None, "about": None, "hebrew_only": False},
    BEREL: {"name": "BEREL_3.0", "by": "Dicta: The Israel Center for Text Analysis",
            "spdx": "Apache-2.0", "licence": "Apache 2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0",
            "copy": "Apache-2.0.txt",
            "about": "BEREL_3.0 של דיקטה, מודל שפה לעברית רבנית (Shmidman ואחרים, 2022, arXiv:2208.01875)",
            "hebrew_only": True},
}

OURS = {"spdx": "CC-BY-NC-4.0", "licence": "CC BY-NC 4.0", "url": "https://creativecommons.org/licenses/by-nc/4.0/",
        "copy": "CC-BY-NC-4.0.txt"}
RELEASED = f", and released under {OURS['licence']}"
# The day the user decided that what was released before OURS is offered under it too
EARLIER = "2026-12-08"


def credit(base: str) -> str:
    """The base's credit as a manifest's attribution starts: its name, who made it, its licence."""
    b = BASES[base]
    return f"{b['name']} by {b['by']}, {b['licence']}"


def relicense(spec: dict, base: str) -> None:
    """A pardes-model.json from before OURS, which names its base's licence, as the project releases the model now: the
    licence, and what the project made of the base after the base's credit as here."""
    made = spec["attribution"].split("; ", 1)[1:]
    spec["license"] = OURS["spdx"]
    spec["attribution"] = "; ".join([credit(base)] + [part.removesuffix(RELEASED) + RELEASED for part in made])
