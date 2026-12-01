"""package_pack.py on small made-up models and an index: the files a pack holds, of a model of one part and of two
(joint_model.py, format 2), the model's format in the manifest, the files checked against their pardes-model.json, a
model's passage table beside it (highlight_table.py), the licence of every model the pack's model started from, and
--verify.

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
from pardes_semantic.bases import BEREL, DICTA  # noqa: E402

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
            "tokenizer": "tokenizer.json", "tokenizerSha256": sha(folder / "tokenizer.json"), "dimension": dimension}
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
            "dimension": 384}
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
                         "pardes-model/NOTICE.md", "pardes.vec.lucene/_0.vec", "pardes.vec.lucene/segments_1"]
        assert (manifest["formatVersion"], manifest["pack"], manifest["modelFormat"]) == (1, 5, 1)
        assert (manifest["model"], manifest["library"], manifest["lines"]) == ("tuned@abc1234/pardes-clean-1", LIBRARY, 7)
        assert manifest["bases"] == [DICTA]


def test_a_model_of_two_parts_is_packed_with_its_parts_its_projection_and_its_licence():
    with tempfile.TemporaryDirectory() as t:
        manifest, names = packed(Path(t), joint(Path(t) / "model"), 6)
        assert names == ["pardes-model/pardes-model.json", "pardes-model/projection.f32",
                         "pardes-model/a/pardes-model.json", "pardes-model/a/model.int8.onnx",
                         "pardes-model/a/tokenizer.json", "pardes-model/b/pardes-model.json",
                         "pardes-model/b/model.int8.onnx", "pardes-model/b/tokenizer.json", "pardes-model/NOTICE.md",
                         "pardes-model/LICENSE-Apache-2.0.txt", "pardes.vec.lucene/_0.vec", "pardes.vec.lucene/segments_1"]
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


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
