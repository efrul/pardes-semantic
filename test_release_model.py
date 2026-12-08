"""release_model.py on small made-up model folders: the id the app checks, the shape, the account kept out, the zip
and its parts, the notes, the licence the model is released under and the licence of its base, and an earlier release
issued again under the project's licence.

    python test_release_model.py      (or pytest)
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_model as r  # noqa: E402

OWNER = "someone"


def st_model(root: Path, name: str = "student") -> Path:
    """A sentence-transformers folder as distill_model.py saves one: a 7-layer model of Dicta's (NeoBERT) projected to
    384 dims."""
    d = root / name
    (d / "1_Pooling").mkdir(parents=True)
    (d / "2_Dense").mkdir()
    (d / "model.safetensors").write_bytes(os.urandom(3000))
    (d / "2_Dense" / "model.safetensors").write_bytes(os.urandom(500))
    (d / "config.json").write_text(json.dumps({"model_type": "neobert", "hidden_size": 768, "num_hidden_layers": 7}),
                                   "utf-8")
    (d / "2_Dense" / "config.json").write_text(json.dumps({"in_features": 768, "out_features": 384}), "utf-8")
    (d / "modules.json").write_text(json.dumps([
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.models.Dense"}]), "utf-8")
    return d


def model_id(source: Path) -> str:
    """pardes_semantic.model.model_id, as it is (that module needs torch)."""
    h = hashlib.sha256()
    for f in sorted(source.rglob("*.safetensors")):
        h.update(f.read_bytes())
    return f"{source.name}@{h.hexdigest()[:7]}/{r.CLEANER_ID}"


def test_the_id_is_the_apps():
    with tempfile.TemporaryDirectory() as t:
        d = st_model(Path(t))
        info = r.describe("student", d)
        assert info["id"] == model_id(d)
        assert (info["dimension"], info["layers"]) == (384, 7)


def test_onnx_model_checked_against_its_manifest():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "model-student"
        d.mkdir()
        (d / "model.int8.onnx").write_bytes(b"onnx")
        (d / "tokenizer.json").write_text("{}", "utf-8")
        (d / "NOTICE.md").write_text("notice", "utf-8")
        manifest = {"id": "student@695cbe2/pardes-clean-1", "dimension": 384, "onnx": "model.int8.onnx",
                    "onnxSha256": r.sha256(d / "model.int8.onnx"), "tokenizer": "tokenizer.json",
                    "tokenizerSha256": r.sha256(d / "tokenizer.json"), "license": "CC-BY-NC-4.0"}
        (d / "pardes-model.json").write_text(json.dumps(manifest), "utf-8")
        assert r.describe("student-onnx", d)["id"] == "student@695cbe2/pardes-clean-1"
        # A model exported before the project's licence changed names its base's
        (d / "pardes-model.json").write_text(json.dumps(manifest | {"license": "CC-BY-4.0"}), "utf-8")
        try:
            r.describe("student-onnx", d)
            raise AssertionError("an ONNX model that names another licence was released")
        except r.Refused as e:
            assert "names the licence CC-BY-4.0, not CC-BY-NC-4.0" in str(e)
        (d / "pardes-model.json").write_text(json.dumps(manifest), "utf-8")
        (d / "model.int8.onnx").write_bytes(b"other")
        try:
            r.describe("student-onnx", d)
            raise AssertionError("a changed ONNX file was released")
        except r.Refused:
            pass


def test_the_account_rewritten_in_paths_only():
    with tempfile.TemporaryDirectory() as t:
        d = st_model(Path(t))
        config = {"_name_or_path": f"/kaggle/input/notebooks/{OWNER}/pardes-semantic-train/teacher",
                  "base": "Someone/pardes-semantic-train"}
        (d / "config_sentence_transformers.json").write_text(json.dumps(config), "utf-8")
        # A word of the vocabulary that is the account's name is not a path: kept
        (d / "tokenizer.json").write_text(json.dumps({"vocab": {OWNER: 5, "x": 6}}), "utf-8")
        assert r.scrub(d, OWNER) == 1
        rewritten = json.loads((d / "config_sentence_transformers.json").read_text("utf-8"))
        assert rewritten == {"_name_or_path": "/kaggle/input/notebooks/<owner>/pardes-semantic-train/teacher",
                             "base": "<owner>/pardes-semantic-train"}
        assert OWNER in (d / "tokenizer.json").read_text("utf-8")


def test_the_account_in_a_binary_file_or_a_name_refused():
    for where in ("binary", "name"):
        with tempfile.TemporaryDirectory() as t:
            d = st_model(Path(t))
            if where == "binary":
                (d / "model.safetensors").write_bytes(b"\x00\x01/kaggle/input/" + OWNER.encode() + b"/x\x00")
            else:
                (d / f"{OWNER}.txt").write_text("x", "utf-8")
            try:
                r.scrub(d, OWNER)
                raise AssertionError(f"the account's name in a {where} was released")
            except r.Refused as e:
                assert OWNER not in str(e)


def test_the_account_as_a_word_outside_a_path_refused():
    for where in ("json", "url", "binary"):
        with tempfile.TemporaryDirectory() as t:
            d = st_model(Path(t))
            if where == "json":
                (d / "config_sentence_transformers.json").write_text(json.dumps({"author": OWNER}), "utf-8")
            elif where == "url":
                (d / "notes.md").write_text(f"see https://www.kaggle.com/{OWNER}", "utf-8")
            else:
                (d / "training_args.bin").write_bytes(b"\x80\x04user\x00" + OWNER.upper().encode() + b"\x00")
            try:
                r.scrub(d, OWNER)
                raise AssertionError(f"the account's name in a {where} was released")
            except r.Refused as e:
                assert OWNER not in str(e).lower()
    # A longer word that holds the name is another word
    with tempfile.TemporaryDirectory() as t:
        d = st_model(Path(t))
        (d / "notes.md").write_text(f"{OWNER}s and x{OWNER}", "utf-8")
        assert r.scrub(d, OWNER) == 0


def test_the_librarys_model_card_is_not_released():
    with tempfile.TemporaryDirectory() as t:
        d = berel_model(Path(t))
        sample = "שורה מנתוני האימון"
        (d / "README.md").write_text(
            "---\ntags:\n- sentence-transformers\nbase_model: dicta-il/BEREL_3.0\nwidget:\n"
            f"- source_sentence: {sample}\n  sentences:\n  - {sample}\n---\n\n# SentenceTransformer\n\n"
            f"## Usage\n\nsentences = ['{sample}']\n\n### Samples\n\n| anchor | positive |\n| {sample} | {sample} |\n"
            f"\ntrained in /kaggle/working by {OWNER}\n", "utf-8")
        os.environ["KAGGLE_OWNER"] = OWNER
        try:
            args = argparse.Namespace(model="tuned", folder=d, out=Path(t) / "release", meta=Path(t) / "meta",
                                      version="", kernel="", note="", tag="", repo_url="https://github.com/x/y",
                                      commit="abc123", part_bytes=r.PART_BYTES, reissue=None)
            r.release(args)
        finally:
            del os.environ["KAGGLE_OWNER"]
        tag = (Path(t) / "meta" / "tag.txt").read_text("utf-8")
        with zipfile.ZipFile(Path(t) / "release" / f"{tag}.zip") as z:
            card = z.read("tuned/README.md").decode("utf-8")
        assert sample not in card and OWNER not in card and "widget" not in card
        assert "base_model: dicta-il/BEREL_3.0" in card and "license: cc-by-nc-4.0" in card
        assert "(Apache 2.0), and released by the Pardes project under\n[CC BY-NC 4.0]" in card
        assert tag.split("-")[1] in card and "768 dimensions" in card
        # Released again from the same folder, its card names the same base
        assert r.base_of("tuned", d) == "dicta-il/BEREL_3.0"


def test_parts_join_to_the_zip():
    with tempfile.TemporaryDirectory() as t:
        d = st_model(Path(t))
        notice = Path(t) / "NOTICE.md"
        notice.write_text("notice", "utf-8")
        files, digest, size = r.pack(d, "student", {"NOTICE.md": notice}, Path(t) / "out", "student-abc",
                                     part_bytes=1000)
        assert len(files) > 1 and [f.name for f in files][:2] == ["student-abc.zip.001", "student-abc.zip.002"]
        joined = Path(t) / "joined.zip"
        joined.write_bytes(b"".join(f.read_bytes() for f in files))
        assert r.sha256(joined) == digest and joined.stat().st_size == size
        with zipfile.ZipFile(joined) as z:
            names = set(z.namelist())
        assert {"student/model.safetensors", "student/2_Dense/config.json", "student/NOTICE.md"} <= names


def test_release_and_its_notes():
    with tempfile.TemporaryDirectory() as t:
        d = st_model(Path(t))
        os.environ["KAGGLE_OWNER"] = OWNER
        try:
            for note in (f"of {OWNER}'s run", ""):
                args = argparse.Namespace(model="student", folder=d, out=Path(t) / "release", meta=Path(t) / "meta",
                                          version="", kernel="", note=note, tag="", repo_url="https://github.com/x/y",
                                          commit="abc123", part_bytes=r.PART_BYTES, reissue=None)
                if note:
                    try:
                        r.release(args)
                        raise AssertionError("a note naming the account was released")
                    except r.Refused:
                        continue
                r.release(args)
        finally:
            del os.environ["KAGGLE_OWNER"]
        short = model_id(d).split("/")[0]
        assert (Path(t) / "meta" / "tag.txt").read_text("utf-8") == f"student-{short.split('@')[1]}"
        assert (Path(t) / "meta" / "title.txt").read_text("utf-8") == f"התלמיד · {short}"
        notes = (Path(t) / "meta" / "notes.md").read_text("utf-8")
        assert model_id(d) in notes and "384 ממדים, 7 שכבות" in notes
        # The licence the model is released under, then its base's
        assert "מופץ לפי [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)" in notes
        assert "שמופץ לפי [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)" in notes
        assert "`student/LICENSE-CC-BY-NC-4.0.txt`, הטקסט של הרישיון. דיקטה" in notes
        assert "NOTICE.md and LICENSE-CC-BY-NC-4.0.txt, the licence's text, travel with it" in notes
        assert "https://github.com/x/y/blob/abc123/kaggle_run.py" in notes and "{" not in notes.split("```")[0]
        sums = (Path(t) / "release" / "SHA256SUMS").read_text("utf-8").split()
        assert sums[1] == f"student-{short.split('@')[1]}.zip"
        with zipfile.ZipFile(Path(t) / "release" / sums[1]) as z:
            licence = z.read("student/LICENSE-CC-BY-NC-4.0.txt").decode("utf-8")
            notice = z.read("student/NOTICE.md").decode("utf-8")
            assert "license: cc-by-nc-4.0" in z.read("student/README.md").decode("utf-8")
        assert licence.startswith("Attribution-NonCommercial 4.0 International") and "CC BY-NC 4.0" in notice


def berel_model(root: Path, card: str | None = "base_model: dicta-il/BEREL_3.0") -> Path:
    """A folder as the stage tune leaves one when it starts from BEREL on the Hub (kaggle_run.py --start-hub): BERT's
    weights, mean pooling, and a model card that names its base."""
    d = root / "tuned"
    (d / "1_Pooling").mkdir(parents=True)
    (d / "model.safetensors").write_bytes(os.urandom(3000))
    (d / "config.json").write_text(json.dumps({"model_type": "bert", "hidden_size": 768, "num_hidden_layers": 12,
                                               "rabbinic": True}), "utf-8")
    (d / "modules.json").write_text(json.dumps([
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}]), "utf-8")
    if card is not None:
        (d / "README.md").write_text(f"---\ntags:\n- sentence-transformers\n{card}\n---\n\n# base_model: x/y\n",
                                     "utf-8")
    return d


def test_a_model_of_another_family_released_with_its_bases_credit_and_licence_text():
    with tempfile.TemporaryDirectory() as t:
        d = berel_model(Path(t))
        assert r.describe("tuned", d)["base"] == "dicta-il/BEREL_3.0"
        args = argparse.Namespace(model="tuned", folder=d, out=Path(t) / "release", meta=Path(t) / "meta", version="",
                                  kernel="berel1", note="", tag="", repo_url="https://github.com/x/y",
                                  commit="abc123", part_bytes=r.PART_BYTES, reissue=None)
        r.release(args)
        short = model_id(d).split("/")[0]
        assert (Path(t) / "meta" / "title.txt").read_text("utf-8") == f"המורה אחרי השאלות, מ־BEREL_3.0 · {short}"
        notes = (Path(t) / "meta" / "notes.md").read_text("utf-8")
        assert "--start-hub dicta-il/BEREL_3.0" in notes and "בריצה `berel1`" in notes and "12 שכבות" in notes
        assert "[Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)" in notes and "CC BY 4.0" not in notes
        assert "מופץ לפי [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)" in notes
        assert "`tuned/LICENSE-CC-BY-NC-4.0.txt`, הטקסט של הרישיון, ואת `tuned/LICENSE-Apache-2.0.txt`, הטקסט של " \
               "הרישיון של BEREL_3.0. דיקטה" in notes and "neodictabert" not in notes
        assert "LICENSE-CC-BY-NC-4.0.txt and LICENSE-Apache-2.0.txt, the two licences' texts, travel with it" in notes
        with zipfile.ZipFile(Path(t) / "release" / f"tuned-{short.split('@')[1]}.zip") as z:
            licence = z.read("tuned/LICENSE-Apache-2.0.txt").decode("utf-8")
            own = z.read("tuned/LICENSE-CC-BY-NC-4.0.txt").decode("utf-8")
            notice = z.read("tuned/NOTICE.md").decode("utf-8")
        assert "Apache License" in licence and "Version 2.0, January 2004" in licence
        assert own.startswith("Attribution-NonCommercial 4.0 International")
        assert "https://huggingface.co/dicta-il/BEREL_3.0" in notice


def test_a_notice_from_before_the_licence_changed_is_refused():
    with tempfile.TemporaryDirectory() as t:
        d = berel_model(Path(t))
        (d / "NOTICE.md").write_text("BEREL 3.0, https://huggingface.co/dicta-il/BEREL_3.0, Apache 2.0", "utf-8")
        args = argparse.Namespace(model="tuned", folder=d, out=Path(t) / "release", meta=Path(t) / "meta", version="",
                                  kernel="", note="", tag="", repo_url="https://github.com/x/y", commit="abc123",
                                  part_bytes=r.PART_BYTES, reissue=None)
        try:
            r.release(args)
            raise AssertionError("a model was released with a notice that does not name its licence")
        except r.Refused as e:
            assert "does not name CC BY-NC 4.0" in str(e)


def reissue(t: Path, model: str, folder: Path, written: str, tag: str = "") -> None:
    """release_model.py --reissue on [folder], the one an earlier release's zip held, with the notes [written]."""
    (t / "notes.md").write_text(written, "utf-8")
    r.release(argparse.Namespace(model=model, folder=folder, out=t / "again", meta=t / "meta", version="", kernel="",
                                 note="", tag=tag, repo_url="https://github.com/x/y", commit="abc123",
                                 part_bytes=r.PART_BYTES, reissue=t / "notes.md"))


EARLIER_NOTES = ("מורה 5, מהריצה `berel1`.\r\n\r\n- **מקור:** הפלט האחרון שלו ב־2026-11-29.\r\n\r\n**קבצים**\r\n"
                 "- `tuned-0000000.zip`: 682 MB.\r\n\r\n**רישיון**\r\nהמודל מופץ לפי Apache 2.0.\r\n")


def test_an_earlier_release_issued_again_under_the_projects_licence():
    with tempfile.TemporaryDirectory() as t:
        d = berel_model(Path(t))
        (d / "NOTICE.md").write_text("BEREL 3.0, https://huggingface.co/dicta-il/BEREL_3.0, Apache 2.0", "utf-8")
        (d / "LICENSE-Apache-2.0.txt").write_bytes((r.LICENSES / "Apache-2.0.txt").read_bytes())
        weights = r.sha256(d / "model.safetensors")
        short = model_id(d).split("/")[0]
        tag = f"tuned-{short.split('@')[1]}"
        # The tag names the weights' hash: another release's zip is not issued under this one's tag
        try:
            reissue(Path(t), "tuned", d, EARLIER_NOTES, tag="tuned-0000000")
            raise AssertionError("a folder of other weights was issued under a release's tag")
        except r.Refused as e:
            assert "is not the release of this model" in str(e)
        (d / "NOTICE.md").write_text("BEREL 3.0, https://huggingface.co/dicta-il/BEREL_3.0, Apache 2.0", "utf-8")
        reissue(Path(t), "tuned", d, EARLIER_NOTES, tag=tag)
        assert (Path(t) / "meta" / "tag.txt").read_text("utf-8") == tag
        notes = (Path(t) / "meta" / "notes.md").read_text("utf-8")
        # What the model is and where it came from, as they were written; the files and the licence, this run's
        assert notes.startswith("מורה 5, מהריצה `berel1`.\n\n- **מקור:** הפלט האחרון שלו ב־2026-11-29.\n\n**קבצים**\n")
        assert "\r" not in notes and "682 MB" not in notes and "המודל מופץ לפי Apache 2.0." not in notes
        assert "המודל מופץ לפי [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)" in notes
        assert "בהחלטת פרדס מ־2026-12-08, גם המודל הזה מופץ מכאן לפי CC BY-NC 4.0. לפני כן הוא הופץ כאן לפי " \
               "[Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), ומי שקיבל אותו לפי Apache 2.0 " \
               "מחזיק בו" in notes
        assert "וחדשים בו `NOTICE.md`, כרטיס המודל וטקסט הרישיון.\n\nפרדס מבוסס על" in notes
        assert notes.endswith("travel with it. Before the project's decision of 2026-12-08 it was released here under "
                              "Apache 2.0: a copy received under Apache 2.0 keeps it.\n")
        with zipfile.ZipFile(Path(t) / "again" / f"{tag}.zip") as z:
            assert "CC BY-NC 4.0" in z.read("tuned/NOTICE.md").decode("utf-8")
            assert "license: cc-by-nc-4.0" in z.read("tuned/README.md").decode("utf-8")
            assert z.read("tuned/LICENSE-CC-BY-NC-4.0.txt").startswith(b"Attribution-NonCommercial 4.0 International")
            assert "Apache License" in z.read("tuned/LICENSE-Apache-2.0.txt").decode("utf-8")
            assert hashlib.sha256(z.read("tuned/model.safetensors")).hexdigest() == weights
        # Issued again already: its notice names the project's licence
        try:
            reissue(Path(t), "tuned", d, EARLIER_NOTES, tag=tag)
            raise AssertionError("a model already under the project's licence was issued again")
        except r.Refused as e:
            assert "is under CC BY-NC 4.0 already" in str(e)


def test_an_earlier_onnx_model_issued_again_names_the_licence_in_its_manifest():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "pardes-model"
        d.mkdir()
        (d / "model.int8.onnx").write_bytes(b"onnx")
        (d / "tokenizer.json").write_text("{}", "utf-8")
        (d / "NOTICE.md").write_text("neodictabert-bilingual-embed, CC BY 4.0", "utf-8")
        made = "fine-tuned on the library's links, converted to ONNX and quantized to int8 by Pardes"
        manifest = {"id": "student@695cbe2/pardes-clean-1", "dimension": 384, "onnx": "model.int8.onnx",
                    "onnxSha256": r.sha256(d / "model.int8.onnx"), "tokenizer": "tokenizer.json",
                    "tokenizerSha256": r.sha256(d / "tokenizer.json"), "license": "CC-BY-4.0", "derived": True,
                    "baseModel": "dicta-il/neodictabert-bilingual-embed",
                    "attribution": f"neodictabert-bilingual-embed by Dicta: The Israel Center for Text Analysis, "
                                   f"CC BY 4.0; {made}"}
        (d / "pardes-model.json").write_text(json.dumps(manifest), "utf-8")
        written = "התלמיד כמו שפרדס מריץ אותו.\n\n**קבצים**\n- `student-onnx-695cbe2.zip`\n\n**רישיון**\nCC BY 4.0\n"
        # Notes that are not a model's release's, and a base converted as it is, which is not the project's
        try:
            reissue(Path(t), "student-onnx", d, "קובצי החיפוש לפי משמעות, גרסה 5")
            raise AssertionError("notes without files were taken for a model's release's")
        except r.Refused as e:
            assert "no files in it" in str(e)
        (d / "pardes-model.json").write_text(json.dumps(manifest | {"derived": False}), "utf-8")
        try:
            reissue(Path(t), "student-onnx", d, written)
            raise AssertionError("a base converted as it is was issued under the project's licence")
        except r.Refused as e:
            assert "not the project's to release" in str(e)
        (d / "NOTICE.md").write_text("neodictabert-bilingual-embed, CC BY 4.0", "utf-8")
        (d / "pardes-model.json").write_text(json.dumps(manifest), "utf-8")
        reissue(Path(t), "student-onnx", d, written)
        assert (Path(t) / "meta" / "tag.txt").read_text("utf-8") == "student-onnx-695cbe2"
        notes = (Path(t) / "meta" / "notes.md").read_text("utf-8")
        assert "לפני כן הוא הופץ כאן לפי [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)" in notes
        assert "וחדשים בו שדות הרישיון ב־`pardes-model.json`, `NOTICE.md` וטקסט הרישיון." in notes
        with zipfile.ZipFile(Path(t) / "again" / "student-onnx-695cbe2.zip") as z:
            again = json.loads(z.read("pardes-model/pardes-model.json"))
            assert "CC BY-NC 4.0" in z.read("pardes-model/NOTICE.md").decode("utf-8")
            assert z.read("pardes-model/model.int8.onnx") == b"onnx"
        assert again["license"] == "CC-BY-NC-4.0" and again["id"] == manifest["id"]
        assert again["attribution"] == manifest["attribution"] + ", and released under CC BY-NC 4.0"


def test_a_base_without_a_checked_licence_refused():
    for card in ("base_model: someone/other-model", "base_model:\n- someone/other-model", None):
        with tempfile.TemporaryDirectory() as t:
            d = berel_model(Path(t), card)
            try:
                r.describe("tuned", d)
                raise AssertionError(f"a model with {card!r} was released")
            except r.Refused:
                pass
    # The list form of the card's base_model, as a known base
    with tempfile.TemporaryDirectory() as t:
        assert r.describe("tuned", berel_model(Path(t), "base_model:\n- dicta-il/BEREL_3.0"))["base"] == \
            "dicta-il/BEREL_3.0"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
