"""A trained model made a release of this repository (models.yml): the folder its Kaggle stage left (kaggle_run.py),
checked and zipped, with the release's tag, title and notes. The model is named by its id, the one the app's
manifest and the vector index carry (pardes_semantic.model.model_id): the folder's name, then the first 7 hex digits
of the sha256 of its weights, then the cleaner.

    python release_model.py --source-of student          # "distill student": the stage and its output folder
    python release_model.py --model student --folder dl/student --out release --meta meta [--version 12] [--note …]
    python release_model.py --model tuned --folder dl/tuned --kernel berel1 …   # a stage run as kaggle_run.py --as
    python release_model.py --model tuned --folder old/tuned --reissue old/notes.md --tag tuned-f65e398 …

release/: <tag>.zip, or <tag>.zip.001, .002… under GitHub's 2 GiB per file, and SHA256SUMS: the release's files.
meta/: tag.txt, title.txt and notes.md. The Kaggle account is never named in what is released: with its name in
$KAGGLE_OWNER, a path or a kernel's name that holds it is rewritten to <owner> in a text file, and anywhere else (a
binary file, a file's name, the note, a word of a text file that is no path) it stops the release; only a tokenizer's
vocabulary may hold it, as a word of the language.

A sentence-transformers folder is released with a model card written here (CARD): the card the library writes prints
rows of the training data (its widget, its usage example, its table of samples), and the library's lines, the
questions and the users' searches are not published.

The licence is the one the project releases its models under (pardes_semantic/bases.py's OURS: CC BY-NC 4.0 since
2026-12-07), and its text is zipped beside the model. The credit is the model's base's (BASES): Dicta's
neodictabert-bilingual-embed, or a model of another family the stage started from (kaggle_run.py --start-hub, as
BEREL_3.0), with the text of the base's licence where it asks for a copy. Refused: a base without a checked licence, a
release whose NOTICE.md does not credit its base or does not name the licence, and an ONNX model whose manifest names
another licence (one exported before that date: export it again).

--reissue: a model released before that date, under its base's licence, issued again under the project's (the user's
decision of 2026-12-08, bases.py's EARLIER; model-licence.yml). The folder is the one the release's zip held, and the
file given is the release's notes. The weights stay as they are, and so does the tag, which names their hash: a folder
of other weights is refused. The notice it was released with gives way to this repository's, its model card is written
again, an ONNX model's manifest names the licence (relicense), and the licence's text is zipped beside them. Of the
notes, what the model is and where it came from stay as they were written; the files and the licence are written
again, and say under which licence the model was released before, and that a copy received under it keeps it.
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pardes_semantic.bases import BASES, DICTA, EARLIER, LICENSES, OURS, relicense  # noqa: E402  licences and credits
from pardes_semantic.clean import CLEANER_ID  # noqa: E402

# The model: its Kaggle stage, the folder of the stage's output, the folder in the zip, and its name on the release
KINDS = {
    "teacher": ("train", "teacher", "teacher", "המורה"),
    "tuned": ("tune", "tuned", "tuned", "המורה אחרי השאלות"),
    "student": ("distill", "student", "student", "התלמיד"),
    "student-onnx": ("embed", "model-student", "pardes-model", "התלמיד ל־ONNX"),
}


# Under GitHub's 2 GiB (2,147,483,648 bytes) per release file
PART_BYTES = 2_000_000_000

TEXT = {".json", ".md", ".txt", ".py", ".yaml", ".yml", ".jinja", ".cfg", ".ini", ".csv", ".tsv"}
OWNER_TEXT = "<owner>"

DESCRIPTION = {
    "teacher": "המודל של דיקטה, neodictabert-bilingual-embed, מאומן על זוגות מהקישורים של הספרייה: שלב `train` של "
               "`kaggle_run.py`.",
    "tuned": "המורה של `train` אחרי אימון נוסף על שאלות האימון של train-v2 ועל חלק מזוגות הקישורים: שלב `tune`. ממנו "
             "מזקקים תלמיד (`distill --teacher tuned`).",
    "student": "המורה מזוקק למודל קטן ומהיר יותר: שלב `distill`.",
    "student-onnx": "התלמיד כמו שפרדס מריץ אותו, מיוצא ב־ONNX עם משקלים ב־int8, עם `tokenizer.json` ו־`pardes-model.json`: "
                    "שלב `embed`. זו התיקייה `pardes-model` של קובצי החיפוש לפי משמעות של פרדס שיש להם אותו מזהה.",
}

USE_TORCH = """\
**שימוש**
```python
# pip install -r requirements.txt, בריפו הזה
from pardes_semantic import model as m
from pardes_semantic.clean import clean

loaded = m.load(source="{inner}")      # התיקייה מתוך ה־zip
q = m.embed(loaded, [m.QUERY_PREFIX + clean("מי שאכל ושכח ולא בירך")], m.QUERY_MAX_TOKENS)
d = m.embed(loaded, [m.DOCUMENT_PREFIX + clean(t) for t in texts], m.DOCUMENT_MAX_TOKENS)
scores = q @ d.T                       # הווקטורים מנורמלים
```
השאילתה מתחילה ב־`query: ` והשורות בלי תחילית. שתיהן עוברות קודם את `pardes_semantic/clean.py`, כמו באימון ובפרדס. \
`export_onnx.py --source {inner}` מייצא אותו למודל שפרדס טוען.
"""

USE_ONNX = """\
**שימוש**
פרדס משתמש במודל רק עם אינדקס וקטורים שהוטמע בו, עם אותו מזהה. להתקנה בפרדס מורידים את קובצי החיפוש לפי משמעות \
מ[עמוד הגרסאות של פרדס](https://github.com/efrul/Pardes/releases), או מתוך היישום: הגדרות › ניהול נתונים › חיפוש לפי \
משמעות. בריפו הזה הוא נמדד ב־`embed_corpus.py --backend onnx --model pardes-model` וב־`evaluate.py`.
"""

LICENCE = """\
**רישיון**
המודל מופץ לפי [{ours}]({ours_url}): מותר להשתמש בו, לשתף אותו ולשנות אותו, עם קרדיט לפרדס, לכל שימוש שאינו מסחרי. \
הוא נגזר מ־[{name}](https://huggingface.co/{hub}) של דיקטה: המרכז הישראלי לניתוח טקסטים, שמופץ לפי \
[{licence}]({url}). מי שמעביר אותו הלאה מעביר גם את `{inner}/NOTICE.md` ואת `{inner}/{own}`, הטקסט של הרישיון{copy}. \
דיקטה אינה ממליצה על פרדס. המודל אומן על הטקסטים של הספרייה (SeforimLibrary, מספריא \
ומאוצריא), והרישיונות של הטקסטים הם של המקורות שלהם. טקסט הבבלי שבספרייה, למשל, הוא ב־CC BY-NC.
{earlier}
פרדס מבוסס על [זית](https://github.com/kdroidFilter/Zayit) מאת אליהו גמבש ואינו מטעמו: הוא לא יצר אותו, אינו אחראי לו \
ואינו נותן לו תמיכה. המודל הוא של פרדס, ואינו בא מהחיפוש הסמנטי של זית.

The model is released by the Pardes project under {ours}, for no commercial use. It is derived from {name} by \
Dicta: The Israel Center for Text Analysis, which is under {licence}; {travels}.{earlier_en}
"""

# What the licence's paragraph adds for a model released before the project's licence and issued again under it
EARLIER_HE = """
בהחלטת פרדס מ־{decided}, גם המודל הזה מופץ מכאן לפי {ours}. לפני כן הוא הופץ כאן לפי [{licence}]({url}), ומי שקיבל \
אותו לפי {licence} מחזיק בו לפי אותו רישיון. הקובץ שכאן הוחלף ב־{today}: המשקלים כמו שהיו, וחדשים בו {changed}.
"""
EARLIER_EN = (" Before the project's decision of {decided} it was released here under {licence}: a copy received under "
              "{licence} keeps it.")


CARD = """\
---
base_model: {hub}
license: {spdx}
library_name: sentence-transformers
pipeline_tag: sentence-similarity
---

# {id}

A model of Pardes's search by meaning (https://github.com/efrul/pardes-semantic): {shape}, derived from
[{name}](https://huggingface.co/{hub}) by {by} ({licence}), and released by the Pardes project under
[{ours}]({ours_url}), for no commercial use. `{id}` is the id the app's manifest and the vector index carry.

How it was trained, how to use it and what travels with it are in the notes of the release that holds it, and in
NOTICE.md beside this file. The card sentence-transformers writes is left out: it prints rows of the training data.
"""

# A tokenizer's vocabulary: a word of the language that is the account's name is no naming of the account
VOCABULARY = {"tokenizer.json", "vocab.txt", "vocab.json", "merges.txt"}


class Refused(Exception):
    """What stops the release; its message never holds the account's name."""


def weights_id(folder: Path, name: str) -> str:
    """pardes_semantic.model.model_id of a sentence-transformers folder called [name]."""
    h = hashlib.sha256()
    for f in sorted(folder.rglob("*.safetensors")):
        with f.open("rb") as r:
            for chunk in iter(lambda: r.read(1 << 20), b""):
                h.update(chunk)
    return f"{name}@{h.hexdigest()[:7]}/{CLEANER_ID}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as r:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def card_base(folder: Path) -> str | None:
    """The base model a sentence-transformers folder's model card names in its front matter, if any."""
    card = folder / "README.md"
    text = card.read_text("utf-8") if card.is_file() else ""
    front = text.split("\n---", 1)[0] if text.startswith("---") else ""
    found = re.search(r"^base_model:[ \t]*(?:\n-[ \t]*)?(\S+)[ \t]*$", front, re.M)
    return found.group(1) if found else None


def strip_card(model: str, folder: Path) -> None:
    """Leaves of the library's model card only the base model it names: its rows of the training data are not
    released, nor read for the account's name. write_card writes the released card once the model is described."""
    card = folder / "README.md"
    if model == "student-onnx" or not card.is_file():
        return
    base = card_base(folder)
    if base:
        card.write_text(f"---\nbase_model: {base}\n---\n", "utf-8")
    else:
        card.unlink()


def base_of(model: str, folder: Path) -> str:
    """The Hub model [folder]'s model started from, one of BASES (as above), or Refused."""
    if model == "student-onnx":
        base = json.loads((folder / "pardes-model.json").read_text("utf-8")).get("baseModel") or DICTA
    else:
        found = card_base(folder)
        if found:
            base = found
        elif json.loads((folder / "config.json").read_text("utf-8")).get("model_type") == "neobert":
            base = DICTA
        else:
            raise Refused(f"{folder.name} names no base model in its model card, and its weights are not NeoBERT's")
    if base not in BASES:
        named = base if re.fullmatch(r"[\w.-]+/[\w.-]+", base) else "a local folder"
        raise Refused(f"its base model, {named}, has no checked licence here: TRAINING_PLAN.md, NOTICE.md and "
                      "BASES first")
    return base


def describe(model: str, folder: Path) -> dict:
    """The model's id, dimension, layers and base, after checking the folder holds what such a model has."""
    _, out_folder, _, _ = KINDS[model]
    if model == "student-onnx":
        manifest_path = folder / "pardes-model.json"
        if not manifest_path.is_file():
            raise Refused(f"{folder} has no pardes-model.json")
        manifest = json.loads(manifest_path.read_text("utf-8"))
        for key, digest in (("onnx", "onnxSha256"), ("tokenizer", "tokenizerSha256")):
            f = folder / manifest[key]
            if not f.is_file() or sha256(f) != manifest[digest]:
                raise Refused(f"{f.name} is missing or does not match pardes-model.json")
        if not (folder / "NOTICE.md").is_file():
            raise Refused(f"{folder} has no NOTICE.md")
        if manifest.get("license") != OURS["spdx"]:
            raise Refused(f"its pardes-model.json names the licence {manifest.get('license')}, not {OURS['spdx']}: a "
                          "model exported before 2026-12-07, or a base converted as it is. Export the trained model "
                          "again (export_onnx.py)")
        return {"id": manifest["id"], "dimension": manifest["dimension"], "layers": None,
                "base": base_of(model, folder)}
    if not (folder / "modules.json").is_file() or not any(folder.rglob("*.safetensors")):
        raise Refused(f"{folder} is not a sentence-transformers model (modules.json, *.safetensors)")
    config = json.loads((folder / "config.json").read_text("utf-8"))
    dimension = config.get("hidden_size")
    for module in json.loads((folder / "modules.json").read_text("utf-8")):
        if module.get("type", "").endswith(".Dense"):
            dimension = json.loads((folder / module["path"] / "config.json").read_text("utf-8"))["out_features"]
    layers = next((config[k] for k in ("num_hidden_layers", "num_layers", "n_layers") if k in config), None)
    return {"id": weights_id(folder, out_folder), "dimension": dimension, "layers": layers,
            "base": base_of(model, folder)}


def owner_patterns(owner: str) -> tuple[re.Pattern, re.Pattern]:
    """Where a file names the account: as a path's part or before a kernel's or dataset's name (rewritten in a text
    file), and anywhere as a word (in the file names and the note)."""
    o = re.escape(owner.encode("utf-8"))
    in_path = re.compile(rb"(?<=[/\\])" + o + rb"(?=[/\\])|(?<![A-Za-z0-9_.-])" + o + rb"(?=/pardes-semantic)",
                         re.IGNORECASE)
    word = re.compile(r"(?<![A-Za-z0-9])" + re.escape(owner) + r"(?![A-Za-z0-9])", re.IGNORECASE)
    return in_path, word


def scrub(folder: Path, owner: str) -> int:
    """Rewrites to <owner> what names [owner] in a path in the folder's text files; how many files it rewrote. Refused
    when a file's name holds it, or when a file still holds it as a word after that (a binary file, a text that names
    it outside a path); a tokenizer's vocabulary is not asked."""
    if not owner:
        return 0
    in_path, word = owner_patterns(owner)
    left = re.compile(word.pattern.encode("utf-8"), re.IGNORECASE)
    rewritten = 0
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        rel = f.relative_to(folder).as_posix()
        if word.search(rel):
            raise Refused(f"a file's name in {folder.name} names the Kaggle account")
        data = f.read_bytes()
        text = f.suffix.lower() in TEXT or f.name == "README"
        if in_path.search(data):
            if not text:
                raise Refused(f"{rel} names the Kaggle account and is not a text file: not released")
            data = in_path.sub(OWNER_TEXT.encode(), data)
            f.write_bytes(data)
            rewritten += 1
        if f.name not in VOCABULARY and left.search(data):
            raise Refused(f"{rel} names the Kaggle account outside a path: not released")
    return rewritten


def write_card(model: str, folder: Path, info: dict) -> None:
    """The model card released with a sentence-transformers folder, in place of the library's own (CARD)."""
    if model == "student-onnx":
        return
    base = BASES[info["base"]]
    shape = f"{info['dimension']} dimensions" + (f", {info['layers']} layers" if info["layers"] else "")
    (folder / "README.md").write_text(CARD.format(
        hub=info["base"], spdx=OURS["spdx"].lower(), id=info["id"], shape=shape, name=base["name"], by=base["by"],
        licence=base["licence"], ours=OURS["licence"], ours_url=OURS["url"]), "utf-8")


def pack(folder: Path, inner: str, extra: dict[str, Path], out: Path, tag: str,
         part_bytes: int = PART_BYTES) -> tuple[list[Path], str, int]:
    """[folder] zipped as [inner]/ with [extra] beside its files: the release's files (the zip, or its parts), the
    whole zip's sha256 and size."""
    out.mkdir(parents=True, exist_ok=True)
    whole = out / f"{tag}.zip"
    with zipfile.ZipFile(whole, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        names = set()
        for f in sorted(p for p in folder.rglob("*") if p.is_file()):
            name = f.relative_to(folder).as_posix()
            names.add(name)
            z.write(f, f"{inner}/{name}")
        for name, src in extra.items():
            if name not in names:
                z.write(src, f"{inner}/{name}")
    digest, size = sha256(whole), whole.stat().st_size
    if size <= part_bytes:
        return [whole], digest, size
    parts = []
    with whole.open("rb") as r:
        for i in range(1, 1000):
            chunk = r.read(part_bytes)
            if not chunk:
                break
            part = out / f"{tag}.zip.{i:03d}"
            part.write_bytes(chunk)
            parts.append(part)
    whole.unlink()
    return parts, digest, size


def human(size: int) -> str:
    return f"{size / 1e9:.2f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def notes(model: str, info: dict, files: list[Path], digest: str, size: int, *, version: str, note: str,
          repo_url: str, commit: str, today: str, kernel: str = "", head: str = "") -> str:
    """The release's notes. With [head], the notes of a release issued again (earlier_head): the head stays as it was
    written, and the files and the licence after it are this run's."""
    stage, _, inner, _ = KINDS[model]
    base = BASES[info["base"]]
    onnx = model == "student-onnx"
    shape = f"{info['dimension']} ממדים" + (f", {info['layers']} שכבות" if info["layers"] else "")
    run = f", בריצה `{kernel}`" if kernel else ""
    source = f"שלב `{stage}` ב־Kaggle{run}, " + (f"גרסה {version}" if version else f"הפלט האחרון שלו ב־{today}")
    code = f"{repo_url}/blob/{commit}"
    if not base["about"]:
        description = DESCRIPTION[model]
    elif model in ("teacher", "tuned"):
        description = (f"{base['about']}, מאומן לחיפוש בשלב `{stage}` של `kaggle_run.py` עם "
                       f"`--start-hub {info['base']}`, על הנתונים של השלב.")
    else:
        description = f"{DESCRIPTION[model]} המודל שממנו התחיל: {base['about']}."
    own = f"LICENSE-{OURS['copy']}"
    copy = f"LICENSE-{base['copy']}" if base["copy"] else ""
    lines = []
    if note:
        lines += [note, ""]
    lines += [
        description,
        "",
        f"- **מזהה:** `{info['id']}`. " + ("זה גם המזהה של התלמיד שממנו יוצא, ושל אינדקס הווקטורים שהוטמע בו."
                                          if onnx else "אותו מזהה נמצא ב־`pardes-model.json` של מודל ה־ONNX שמיוצא "
                                          "ממנו, ובאינדקס הווקטורים שהוטמע בו."),
        f"- **צורה:** {shape}.",
        f"- **מקור:** {source}. " + (f"הקוד שייצא אותו: [`export_onnx.py`]({code}/export_onnx.py)" if onnx else
                                    f"הקוד שאימן אותו: [`kaggle_run.py`]({code}/kaggle_run.py)")
        + f", והתוכנית: [`TRAINING_PLAN.md`]({code}/TRAINING_PLAN.md).",
        "",
        (USE_ONNX if onnx else USE_TORCH).format(inner=inner),
        "**קבצים**",
    ]
    earlier = {"earlier": "", "earlier_en": ""}
    if head:
        lines = [head, "", "**קבצים**"]
        changed = ("שדות הרישיון ב־`pardes-model.json`, `NOTICE.md` וטקסט הרישיון" if onnx else
                   "`NOTICE.md`, כרטיס המודל וטקסט הרישיון")
        said = {"decided": EARLIER, "today": today, "ours": OURS["licence"], "licence": base["licence"],
                "url": base["url"], "changed": changed}
        earlier = {"earlier": EARLIER_HE.format(**said), "earlier_en": EARLIER_EN.format(**said)}
    tag = files[0].name.split(".zip")[0]
    if len(files) == 1:
        lines.append(f"- `{files[0].name}`: התיקייה `{inner}/`, {human(size)}.")
    else:
        first, last = files[0].name, files[-1].name
        plus = "+".join(f.name for f in files)
        lines.append(f"- `{first}` עד `{last}`: התיקייה `{inner}/` ב־zip אחד של {human(size)}, בחלקים מתחת ל־2 GiB לקובץ "
                     f"של GitHub. מחברים אותם לפני הפריסה: `cat {tag}.zip.0* > {tag}.zip` בלינוקס ובמק, "
                     f"`copy /b {plus} {tag}.zip` ב־Windows, או פותחים את הראשון ב־7-Zip. ה־sha256 של ה־zip המחובר: "
                     f"`{digest}`.")
    lines += ["- `SHA256SUMS`: ה־sha256 של כל קובץ כאן (`sha256sum -c SHA256SUMS`).", "", LICENCE.format(
        inner=inner, name=base["name"], hub=info["base"], licence=base["licence"], url=base["url"],
        ours=OURS["licence"], ours_url=OURS["url"], own=own,
        copy=f", ואת `{inner}/{copy}`, הטקסט של הרישיון של {base['name']}" if copy else "",
        travels=(f"NOTICE.md, {own} and {copy}, the two licences' texts, travel with it" if copy else
                 f"NOTICE.md and {own}, the licence's text, travel with it"), **earlier)]
    return "\n".join(lines)


def earlier_head(written: Path) -> str:
    """Of the notes of a release issued again, what stays as it was written: all that comes before its files."""
    head, found, _ = written.read_text("utf-8").replace("\r\n", "\n").partition("\n**קבצים**\n")
    if not found or not head.strip():
        raise Refused(f"{written.name} is not the notes of a model's release: no files in it")
    return head.rstrip("\n")


def as_ours(model: str, folder: Path) -> None:
    """The folder of a model released before the project's licence, made the folder of a model released under it: its
    notice gives way to this repository's, and an ONNX model's manifest names the licence. Refused: a folder that is
    under the licence already, and a base converted as it is, which is not the project's model."""
    notice = folder / "NOTICE.md"
    if notice.is_file():
        if OURS["licence"] in notice.read_text("utf-8"):
            raise Refused(f"{folder.name} is under {OURS['licence']} already: nothing to issue again")
        notice.write_bytes((HERE / "NOTICE.md").read_bytes())
    if model != "student-onnx":
        return
    manifest_path = folder / "pardes-model.json"
    if not manifest_path.is_file():
        raise Refused(f"{folder} has no pardes-model.json")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    base = manifest.get("baseModel") or DICTA
    if manifest.get("derived") is False or base not in BASES:
        raise Refused("its pardes-model.json is of a base converted as it is, or of a base without a checked licence "
                      "here: not the project's to release under its own licence")
    relicense(manifest, base)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", "utf-8")


def release(args: argparse.Namespace) -> None:
    owner = os.environ.get("KAGGLE_OWNER", "")
    if owner and any(owner_patterns(owner)[1].search(s) for s in (args.note, args.tag)):
        raise Refused("the note or the tag names the Kaggle account")
    stage, _, inner, name = KINDS[args.model]
    if not args.folder.is_dir():
        raise Refused(f"{args.folder} is not there: the output of {stage} has no such folder")
    head = ""
    if args.reissue:
        head = earlier_head(args.reissue)
        as_ours(args.model, args.folder)
    strip_card(args.model, args.folder)
    rewritten = scrub(args.folder, owner)
    if rewritten:
        print(f"{rewritten} files named the Kaggle account in a path: rewritten to {OWNER_TEXT}")
    info = describe(args.model, args.folder)
    write_card(args.model, args.folder, info)
    base = BASES[info["base"]]
    short = info["id"].split("/")[0]
    tag = args.tag or f"{args.model}-{short.split('@')[1]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", tag):
        raise Refused(f"{tag} is not a tag")
    # A release issued again is of the same weights: its tag names their hash
    if args.reissue and tag != f"{args.model}-{short.split('@')[1]}":
        raise Refused(f"{tag} is not the release of this model, whose id is {info['id']}")
    if args.kernel and not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.kernel):
        raise Refused(f"{args.kernel} is not a kernel's name")
    extra = {"NOTICE.md": HERE / "NOTICE.md", f"LICENSE-{OURS['copy']}": LICENSES / OURS["copy"]}
    if base["copy"]:
        extra[f"LICENSE-{base['copy']}"] = LICENSES / base["copy"]
    # The NOTICE.md that travels with it (its own, or this repository's) credits its base and names the licence
    notice = args.folder / "NOTICE.md" if (args.folder / "NOTICE.md").is_file() else extra["NOTICE.md"]
    if f"huggingface.co/{info['base']}" not in notice.read_text("utf-8"):
        raise Refused(f"the NOTICE.md released with it does not credit {info['base']}")
    if OURS["licence"] not in notice.read_text("utf-8"):
        raise Refused(f"the NOTICE.md released with it does not name {OURS['licence']}: a notice from before 2026-12-07")
    if base["about"]:
        name = f"{name}, מ־{base['name']}"
    files, digest, size = pack(args.folder, inner, extra, args.out, tag, args.part_bytes)
    (args.out / "SHA256SUMS").write_text("".join(f"{sha256(f)}  {f.name}\n" for f in files), "utf-8")
    args.meta.mkdir(parents=True, exist_ok=True)
    (args.meta / "tag.txt").write_text(tag, "utf-8")
    (args.meta / "title.txt").write_text(f"{name} · {short}", "utf-8")
    today = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    text = notes(args.model, info, files, digest, size, version=args.version, note=args.note,
                 repo_url=args.repo_url, commit=args.commit, today=today, kernel=args.kernel, head=head)
    (args.meta / "notes.md").write_text(text, "utf-8")
    print(f"{tag}: {info['id']}, {human(size)} in {len(files)} file(s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-of", choices=KINDS, help="print the model's Kaggle stage and output folder, and stop")
    ap.add_argument("--model", choices=KINDS)
    ap.add_argument("--folder", type=Path, help="the model's folder as the stage's output holds it")
    ap.add_argument("--out", type=Path, default=Path("release"), help="the release's files")
    ap.add_argument("--meta", type=Path, default=Path("meta"), help="its tag, title and notes")
    ap.add_argument("--version", default="", help="the stage's version on Kaggle, for the notes (empty: the latest)")
    ap.add_argument("--kernel", default="", help="the name the stage ran under (kaggle_run.py --as), for the notes")
    ap.add_argument("--note", default="", help="a line at the top of the notes")
    ap.add_argument("--tag", default="", help="the tag (default: <model>-<hash of its weights>)")
    ap.add_argument("--reissue", type=Path, help="the notes of an earlier release, whose zip held --folder: the model "
                                                 "issued again under the project's licence, its weights as they are")
    ap.add_argument("--repo-url", default="https://github.com/efrul/pardes-semantic")
    ap.add_argument("--commit", default="main", help="the commit the notes link the code at")
    ap.add_argument("--part-bytes", type=int, default=PART_BYTES)
    args = ap.parse_args()
    if args.source_of:
        stage, folder, _, _ = KINDS[args.source_of]
        print(stage, folder)
        return
    if not args.model or not args.folder:
        ap.error("--model and --folder are needed")
    try:
        release(args)
    except Refused as e:
        sys.exit(f"Not released: {e}")


if __name__ == "__main__":
    main()
