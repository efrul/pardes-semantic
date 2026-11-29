"""The models Pardes's models start from, by their name on the Hub: what they are called, who made them, their licence,
and the text of the licence that travels with a model derived from them when the licence asks for a copy (Apache 2.0,
§4a: licenses/<copy> here, LICENSE-<copy> beside the model). release_model.py, export_onnx.py and joint_model.py read
it, and refuse a base it does not hold.

A model trained here names its base in its model card (sentence-transformers' base_model, when a stage starts from the
Hub: kaggle_run.py --start-hub) or in its pardes-model.json (baseModel). A new base gets its licence's line in
TRAINING_PLAN.md (רישוי) and its credit in NOTICE.md first, then its entry here.
"""

from pathlib import Path

LICENSES = Path(__file__).resolve().parent.parent / "licenses"

DICTA = "dicta-il/neodictabert-bilingual-embed"
BEREL = "dicta-il/BEREL_3.0"

BASES = {
    DICTA: {"name": "neodictabert-bilingual-embed", "by": "Dicta: The Israel Center for Text Analysis",
            "spdx": "CC-BY-4.0", "licence": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/",
            "copy": None, "about": None},
    BEREL: {"name": "BEREL_3.0", "by": "Dicta: The Israel Center for Text Analysis",
            "spdx": "Apache-2.0", "licence": "Apache 2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0",
            "copy": "Apache-2.0.txt",
            "about": "BEREL_3.0 של דיקטה, מודל שפה לעברית רבנית (Shmidman ואחרים, 2022, arXiv:2208.01875)"},
}


def credit(base: str) -> str:
    """The base's credit as a manifest's attribution starts: its name, who made it, its licence."""
    b = BASES[base]
    return f"{b['name']} by {b['by']}, {b['licence']}"
