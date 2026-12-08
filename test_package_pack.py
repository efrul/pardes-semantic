"""package_pack.py on small made-up models and an index: the files a pack holds, of a model of one part and of two
(joint_model.py, format 2), the model's format in the manifest, the files checked against their pardes-model.json, a
model's passage table beside it (highlight_table.py), the licence the pack is released under and the licence of every
model its model started from, --verify, and the small update from an earlier pack (--update-from).

    python test_package_pack.py      (or pytest)
"""

import argparse
import hashlib
import io
import json
import os
import struct
import sys
import tarfile
import tempfile
from pathlib import Path

import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_pack as p  # noqa: E402
from pardes_semantic.bases import BEREL, DICTA, OURS  # noqa: E402

LIBRARY = "v3-20261012193827"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model(folder: Path, ident: str, base: str | None = None, dimension: int = 384) -> Path:
    """A model's folder as export_onnx.py writes one (format 1)."""
    folder.mkdir(parents=True)
    (folder / "model.int8.onnx").write_bytes(os.urandom(2000))
    (folder / "tokenizer.json").write_text("{}", "utf-8")
    (folder / "verify-report.json").write_text("{}", "utf-8")
    spec = {"format": 1, "id": ident, "onnx": "model.int8.onnx", "onnxSha256": sha(folder / "model.int8.onnx"),
            "tokenizer": "tokenizer.json", "tokenizerSha256": sha(folder / "tokenizer.json"), "dimension": dimension,
            "derived": True, "license": OURS["spdx"]}
    if base:
        spec["baseModel"] = base
    (folder / "pardes-model.json").write_text(json.dumps(spec), "utf-8")
    return folder


def joint(folder: Path, second_base: str = BEREL) -> Path:
    """A model of two parts as joint_model.py writes one (format 2)."""
    model(folder / "a", "tuned@aaaaaaa/pardes-clean-1")
    model(folder / "b", "tuned@bbbbbbb/pardes-clean-1", second_base, 768)
    (folder / "projection.f32").write_bytes(os.urandom(64))
    spec = {"format": 2, "id": "joint(tuned@aaaaaaa/pardes-clean-1+tuned@bbbbbbb/pardes-clean-1)@12345678",
            "parts": ["a", "b"], "projection": "projection.f32", "projectionSha256": sha(folder / "projection.f32"),
            "dimension": 384, "license": OURS["spdx"]}
    (folder / "pardes-model.json").write_text(json.dumps(spec), "utf-8")
    return folder


def index(folder: Path, ident: str) -> Path:
    """A vector index's folder: its commit names the model and the library release, as VectorIndexBuilder writes them."""
    folder.mkdir(parents=True)
    (folder / "segments_1").write_bytes(b"\x00model\x00" + ident.encode() + b"\x00db\x00" + LIBRARY.split("-")[-1].encode())
    (folder / "_0.vec").write_bytes(os.urandom(5000))
    (folder / "write.lock").write_bytes(b"")
    return folder


def packed(root: Path, source: Path, number: int) -> tuple[dict, list[str]]:
    """[source] packed with an index of its own: the manifest, and the archive's files."""
    ident = json.loads((source / "pardes-model.json").read_text("utf-8"))["id"]
    lucene = index(root / "pardes.vec.lucene", ident)
    out = root / "pack"
    p.package(argparse.Namespace(model=source, index=lucene, library=LIBRARY, pack=number, lines=7, out=out))
    p.verify(argparse.Namespace(verify=out, model=source, index=lucene))
    manifest = json.loads((out / p.MANIFEST).read_text("utf-8"))
    bundle = b"".join((out / part["file"]).read_bytes() for part in manifest["parts"])
    with tarfile.open(fileobj=io.BytesIO(zstandard.ZstdDecompressor().decompressobj().decompress(bundle))) as tar:
        return manifest, tar.getnames()


def test_a_model_of_one_part_is_packed_as_before():
    with tempfile.TemporaryDirectory() as t:
        manifest, names = packed(Path(t), model(Path(t) / "model", "tuned@abc1234/pardes-clean-1"), 5)
        assert names == ["pardes-model/pardes-model.json", "pardes-model/model.int8.onnx", "pardes-model/tokenizer.json",
                         "pardes-model/NOTICE.md", "pardes-model/LICENSE-CC-BY-NC-4.0.txt", "pardes.vec.lucene/_0.vec",
                         "pardes.vec.lucene/segments_1"]
        assert (manifest["formatVersion"], manifest["pack"], manifest["modelFormat"]) == (1, 5, 1)
        assert (manifest["model"], manifest["library"], manifest["lines"]) == ("tuned@abc1234/pardes-clean-1", LIBRARY, 7)
        assert manifest["bases"] == [DICTA]
        # What efrul/Pardes's semantic-model/release_notes.py writes the notes' licence by
        assert manifest["license"] == "CC-BY-NC-4.0"


def test_a_model_of_two_parts_is_packed_with_its_parts_its_projection_and_its_licence():
    with tempfile.TemporaryDirectory() as t:
        manifest, names = packed(Path(t), joint(Path(t) / "model"), 6)
        assert names == ["pardes-model/pardes-model.json", "pardes-model/projection.f32",
                         "pardes-model/a/pardes-model.json", "pardes-model/a/model.int8.onnx",
                         "pardes-model/a/tokenizer.json", "pardes-model/b/pardes-model.json",
                         "pardes-model/b/model.int8.onnx", "pardes-model/b/tokenizer.json", "pardes-model/NOTICE.md",
                         "pardes-model/LICENSE-CC-BY-NC-4.0.txt", "pardes-model/LICENSE-Apache-2.0.txt",
                         "pardes.vec.lucene/_0.vec", "pardes.vec.lucene/segments_1"]
        # What efrul/Pardes's semantic-release.yml tags the pack by: semantic-f2-6-<library>
        assert (manifest["pack"], manifest["modelFormat"], manifest["dimension"]) == (6, 2, 384)
        assert manifest["model"].startswith("joint(")
        # The release's notes credit each (efrul/Pardes's semantic-model/release_notes.py)
        assert manifest["bases"] == [DICTA, BEREL]


def refused(source: Path) -> str:
    with tempfile.TemporaryDirectory() as t:
        try:
            p.members(source, index(Path(t) / "index", "any"))
        except SystemExit as e:
            return str(e)
    return ""


def test_a_file_that_is_not_the_one_described_is_refused():
    with tempfile.TemporaryDirectory() as t:
        source = joint(Path(t) / "model")
        (source / "b" / "model.int8.onnx").write_bytes(b"another model")
        assert "is not the file pardes-model.json describes" in refused(source)
        source = joint(Path(t) / "other")
        (source / "projection.f32").write_bytes(b"another projection")
        assert "projection.f32 is not the file pardes-model.json describes" in refused(source)


def tabled(folder: Path, learnt_from: str | None = None) -> Path:
    """[folder] (a model's, of one part) with a passage table as highlight_table.py export leaves one: the file, and
    its name and sha256 in pardes-model.json. Its header names the model it was learnt from."""
    spec = json.loads((folder / "pardes-model.json").read_text("utf-8"))
    name = (learnt_from or spec["id"]).encode()
    (folder / "passage-table.bin").write_bytes(
        struct.pack("<4siiifi", b"PPT1", 4, 0, 0, 1.0, len(name)) + name + b"\0" * (-len(name) % 4))
    spec["passageTable"] = {"file": "passage-table.bin", "sha256": sha(folder / "passage-table.bin"), "gap": 0.12, "top": 5}
    (folder / "pardes-model.json").write_text(json.dumps(spec), "utf-8")
    return folder


def test_a_passage_table_travels_beside_its_model():
    with tempfile.TemporaryDirectory() as t:
        manifest, names = packed(Path(t), tabled(model(Path(t) / "model", "tuned@abc1234/pardes-clean-1")), 7)
        assert names[:4] == ["pardes-model/pardes-model.json", "pardes-model/model.int8.onnx",
                             "pardes-model/tokenizer.json", "pardes-model/passage-table.bin"]
        assert manifest["passageTable"] is True
    with tempfile.TemporaryDirectory() as t:
        source = joint(Path(t) / "model")
        tabled(source / "a")
        manifest, names = packed(Path(t), source, 7)
        assert "pardes-model/a/passage-table.bin" in names and "pardes-model/b/passage-table.bin" not in names
        # The release's notes say what the table gives (efrul/Pardes's semantic-model/release_notes.py)
        assert manifest["passageTable"] is True
    with tempfile.TemporaryDirectory() as t:
        manifest, _ = packed(Path(t), joint(Path(t) / "model"), 6)
        assert "passageTable" not in manifest


def test_a_passage_table_of_another_model_or_another_file_is_refused():
    with tempfile.TemporaryDirectory() as t:
        source = tabled(model(Path(t) / "model", "tuned@abc1234/pardes-clean-1"), learnt_from="tuned@other/pardes-clean-1")
        assert "is the passage table of tuned@other/pardes-clean-1" in refused(source)
        source = tabled(model(Path(t) / "changed", "tuned@abc1234/pardes-clean-1"))
        (source / "passage-table.bin").write_bytes(b"another table")
        assert "passage-table.bin is not the file pardes-model.json describes" in refused(source)


def test_a_base_without_a_checked_licence_is_refused():
    with tempfile.TemporaryDirectory() as t:
        assert "someone/model has no checked licence" in refused(joint(Path(t) / "model", "someone/model"))
        assert "someone/model has no checked licence" in refused(model(Path(t) / "one", "tuned@abc/x", "someone/model"))


def relicensed(folder: Path, **changes) -> Path:
    """[folder]'s pardes-model.json with [changes]: a key given as None is taken out."""
    spec = json.loads((folder / "pardes-model.json").read_text("utf-8")) | changes
    (folder / "pardes-model.json").write_text(json.dumps({k: v for k, v in spec.items() if v is not None}), "utf-8")
    return folder


def test_a_model_exported_under_another_licence_is_refused_and_a_base_as_it_is_is_packed():
    with tempfile.TemporaryDirectory() as t:
        old = relicensed(model(Path(t) / "old", "tuned@abc1234/pardes-clean-1", BEREL), license="Apache-2.0")
        assert "names the licence Apache-2.0, not CC-BY-NC-4.0" in refused(old)
        assert "names the licence None, not CC-BY-NC-4.0" in refused(relicensed(joint(Path(t) / "joint"), license=None))
        # Dicta's model converted as it is keeps Dicta's licence; the pack, with the project's index, is the project's
        plain = relicensed(model(Path(t) / "model", "dicta@abc1234/pardes-clean-1"), derived=False, license="CC-BY-4.0")
        manifest, names = packed(Path(t), plain, 9)
        assert manifest["license"] == "CC-BY-NC-4.0" and "pardes-model/LICENSE-CC-BY-NC-4.0.txt" in names


def installed(root: Path, source: Path, lucene: Path, number: int) -> Path:
    """The pack of [source] and [lucene] as the app keeps it beside a library: its two folders, and its number and
    model in pardes-model/pardes-pack.json."""
    for name, path in p.members(source, lucene):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(path.read_bytes())
    ident = json.loads((source / "pardes-model.json").read_text("utf-8"))["id"]
    (root / "pardes-model" / "pardes-pack.json").write_text(json.dumps({"pack": number, "model": ident}), "utf-8")
    return root


def update_of(out: Path, base: int) -> tuple[dict, list[str]]:
    """The update from pack [base] in [out]: its description, and its other files."""
    data = zstandard.ZstdDecompressor().decompressobj().decompress((out / p.update_name(base)).read_bytes())
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        names = tar.getnames()
        assert names[0] == "pardes-update.json"
        return json.loads(tar.extractfile(names[0]).read().decode("utf-8")), names[1:]


def test_a_pack_that_adds_a_passage_table_comes_with_a_small_update_from_the_pack_before():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        source = joint(root / "model")
        ident = json.loads((source / "pardes-model.json").read_text("utf-8"))["id"]
        lucene = index(root / "pardes.vec.lucene", ident)
        before = installed(root / "pack6", source, lucene, 6)
        # A file the earlier pack held and this one does not
        (before / "pardes-model" / "a" / "old-notes.txt").write_text("gone", "utf-8")
        tabled(source / "a")
        out = root / "pack"
        args = argparse.Namespace(model=source, index=lucene, library=LIBRARY, pack=7, lines=7, out=out,
                                  update_from=[before])
        p.package(args)
        manifest = json.loads((out / p.MANIFEST).read_text("utf-8"))
        update = out / "pardes-semantic.update-from-6.tar.zst"
        assert manifest["updates"] == [{"from": 6, "file": update.name, "size": update.stat().st_size, "sha256": sha(update)}]
        described, names = update_of(out, 6)
        assert names == ["pardes-model/a/pardes-model.json", "pardes-model/a/passage-table.bin"]
        assert described == {"formatVersion": 1, "from": 6, "pack": 7, "model": ident, "dimension": 384,
                             "library": LIBRARY, "lines": 7, "removed": ["pardes-model/a/old-notes.txt"]}
        # The bundle is what it would be without the update
        p.verify(argparse.Namespace(verify=out, model=source, index=lucene))
        assert json.loads((out / p.MANIFEST).read_text("utf-8")) == manifest


def test_an_update_is_added_to_a_pack_already_packed_and_its_bundle_stays():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        source = model(root / "model", "tuned@abc1234/pardes-clean-1")
        lucene = index(root / "pardes.vec.lucene", "tuned@abc1234/pardes-clean-1")
        before = installed(root / "pack6", source, lucene, 6)
        tabled(source)
        out = root / "pack"
        p.package(argparse.Namespace(model=source, index=lucene, library=LIBRARY, pack=7, lines=7, out=out))
        packed_before = json.loads((out / p.MANIFEST).read_text("utf-8"))
        assert "updates" not in packed_before
        bundle = sha(out / p.NAME)
        p.verify(argparse.Namespace(verify=out, model=source, index=lucene, update_from=[before]))
        manifest = json.loads((out / p.MANIFEST).read_text("utf-8"))
        assert [u["from"] for u in manifest["updates"]] == [6]
        assert {k: v for k, v in manifest.items() if k != "updates"} == packed_before
        assert sha(out / p.NAME) == bundle
        assert update_of(out, 6)[1] == ["pardes-model/pardes-model.json", "pardes-model/passage-table.bin"]
        # An update that is not the manifest's is refused
        (out / p.update_name(6)).write_bytes(b"another file")
        try:
            p.verify(argparse.Namespace(verify=out, model=source, index=lucene))
        except SystemExit as e:
            assert "its size or sha256 is not the manifest's" in str(e)
        else:
            raise AssertionError("verified")


def no_update(source: Path, lucene: Path, base: Path, number: int = 7) -> str:
    with tempfile.TemporaryDirectory() as t:
        out = Path(t)
        manifest = {"pack": number, "dimension": 384, "library": LIBRARY, "lines": 7,
                    "model": json.loads((source / "pardes-model.json").read_text("utf-8"))["id"]}
        try:
            p.write_update(out, manifest, p.members(source, lucene), base)
        except SystemExit as e:
            return str(e)
    return ""


def test_no_small_update_when_the_index_differs_or_the_earlier_pack_is_not_one():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        source = model(root / "model", "tuned@abc1234/pardes-clean-1")
        lucene = index(root / "pardes.vec.lucene", "tuned@abc1234/pardes-clean-1")
        before = installed(root / "pack6", source, lucene, 6)
        assert "Nothing differs from pack 6" in no_update(source, lucene, before)
        tabled(source)
        assert no_update(source, lucene, before) == ""
        assert "is pack 6, not an earlier one than pack 6" in no_update(source, lucene, before, number=6)
        (lucene / "_0.vec").write_bytes(os.urandom(5000))
        assert "pardes.vec.lucene/_0.vec differs from pack 6's" in no_update(source, lucene, before)
        other = installed(root / "other", model(root / "m2", "tuned@fffffff/pardes-clean-1"), lucene, 5)
        assert "is a pack of tuned@fffffff/pardes-clean-1" in no_update(source, lucene, other)
        (before / "pardes-model" / "pardes-pack.json").unlink()
        assert "pardes-pack.json is missing" in no_update(source, lucene, before)


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
