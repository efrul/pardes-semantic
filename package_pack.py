"""The semantic pack the app installs: the query model and the library's vector index as one .tar.zst, in the format
SeforimLibrary packages the library in (generator/packaging's PackageArtifacts), so that the app's BundleManifest and
BundleParts read it: `<name>.tar.zst`, or when it is larger than PART_BYTES, `<name>.tar.zst.partNN` from 01, all of one
size but a strictly smaller last one, and `<name>.tar.zst.manifest.json` (formatVersion 1: the bundle's size and sha256,
each file's). The manifest also says what the pack holds: its number, the model's id, dimension and format
(modelFormat, pardes-model.json's: efrul/Pardes's semantic-release.yml tags a pack past format 1 so that the apps from
before that format do not take it), the models it started from (bases, by their names on the Hub: the release's notes
credit each), the licence it is released under (license; a pack from before 2026-12-07 names none: it was released
under its bases', and is offered under the project's too since 2026-12-08, in its release's notes), whether the model
brings a passage table (passageTable), the library release the index was built on, and its lines.

    python package_pack.py --model build/model-student --index pardes.vec.lucene --library v3-20261012193827 \
        --pack 2 --out build/pack
    python package_pack.py --verify build/pack --model build/model-student --index pardes.vec.lucene
    python package_pack.py --verify build/pack --model ... --index ... --update-from build/pack6

--update-from names an earlier pack, unpacked as it is installed (pardes-model/ with the pardes-pack.json the app and
the release's zips keep in it, and pardes.vec.lucene/). When the pack differs from it by files of pardes-model/ alone,
its index the same file for file, a small update is written beside the bundle, `pardes-semantic.update-from-<N>.tar.zst`
(N the earlier pack's number): its description first (pardes-update.json: the pack it is for, the pack it makes, and the
earlier pack's files that are gone), then the files that are new or changed. The manifest lists it (updates: from, file,
size, sha256), and an app that holds pack N downloads it in place of the bundle: pack 7 was pack 6 with a passage
table, 16 MB of its 1.93 GB. With --verify, the update is added to a pack already packed, whose bundle stays as it is.

The archive holds pardes-model/ (pardes-model.json, the ONNX model, tokenizer.json, and NOTICE.md from here) and
pardes.vec.lucene/ (without its write.lock), as they go next to seforim.db. Of a model of two parts (joint_model.py,
format 2), pardes-model/ holds its pardes-model.json, its projection, each part's three files in the part's folder,
NOTICE.md from here, and the text of every licence that asks to travel with the model (LICENSE-*, licenses/ here). The
notice has to credit every model the pack's model started from. The pack is released under the project's own licence
(pardes_semantic/bases.py's OURS, CC BY-NC 4.0 since 2026-12-07): the manifest names it (license), its text is in
pardes-model/ of every pack, and a model whose pardes-model.json names another, one exported before that date, is
refused. A model that has a passage table (highlight_table.py:
meaning highlights without a run of the model) brings it too, beside its three files. The bundle is written as a stream (tar,
zstd, then the parts), so it never needs room for itself twice; --verify unpacks it as a stream too, checking every part
against the manifest and every file against its source.
"""

import argparse
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import zstandard

from pardes_semantic import passage_table
from pardes_semantic.bases import BASES, DICTA, LICENSES, OURS

HERE = Path(__file__).resolve().parent
NAME = "pardes-semantic.tar.zst"
MANIFEST = NAME + ".manifest.json"
# A small update's description, its first file (efrul/Pardes's SemanticPack.UPDATE_INFO_NAME)
UPDATE_INFO = "pardes-update.json"
# What the app keeps in an installed pack's model folder, and the release's zips carry: the pack's number and model
PACK_INFO = "pardes-pack.json"
FOLDERS = ("pardes-model", "pardes.vec.lucene")
# SeforimLibrary's split: GitHub caps a release asset at 2 GiB
PART_BYTES = 2_040_109_465
LEVEL = 9  # the int8 vectors: half their size from level 3 on, and level 19 is 20 times slower for 1% more
CHUNK = 8 << 20


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def model_files(folder: Path, name: str) -> tuple[list[tuple[str, Path]], str]:
    """One model's files (their name in the archive under [name], the local file): its pardes-model.json, its ONNX
    model, its tokenizer and, when it has one, its passage table (highlight_table.py), each checked against the sha256
    its pardes-model.json gives, the table against the model too; and the model it started from."""
    spec = json.loads((folder / "pardes-model.json").read_text("utf-8"))
    for key, file in (("onnxSha256", spec["onnx"]), ("tokenizerSha256", spec["tokenizer"])):
        if sha256(folder / file) != spec[key]:
            sys.exit(f"{folder / file} is not the file pardes-model.json describes")
    files = [(f"{name}/{file}", folder / file) for file in ("pardes-model.json", spec["onnx"], spec["tokenizer"])]
    table = spec.get("passageTable")
    if table:
        if sha256(folder / table["file"]) != table["sha256"]:
            sys.exit(f"{folder / table['file']} is not the file pardes-model.json describes")
        # A table learnt from another model picks other passages than this one does: the app refuses it too
        learnt_from = passage_table.model_of(folder / table["file"])
        if learnt_from != spec["id"]:
            sys.exit(f"{folder / table['file']} is the passage table of {learnt_from}, the model is {spec['id']}")
        files.append((f"{name}/{table['file']}", folder / table["file"]))
    return files, spec.get("baseModel") or DICTA


def members(model: Path, index: Path) -> list[tuple[str, Path]]:
    """The archive's files (their name in it, the local file): the model's, checked against its pardes-model.json (of a
    model of two parts, each part's and the projection), the notice, which has to credit every base, the text of the
    licence the pack is released under, each base's licence text when it asks for one, and the index's."""
    return described(model, index)[0]


def described(model: Path, index: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    """members, and the models the pack's model started from, each once."""
    spec = json.loads((model / "pardes-model.json").read_text("utf-8"))
    if spec.get("format", 1) < 2:
        files, base = model_files(model, "pardes-model")
        bases = [base]
    else:
        if sha256(model / spec["projection"]) != spec["projectionSha256"]:
            sys.exit(f"{model / spec['projection']} is not the file pardes-model.json describes")
        files = [("pardes-model/pardes-model.json", model / "pardes-model.json"),
                 (f"pardes-model/{spec['projection']}", model / spec["projection"])]
        bases = []
        for part in spec["parts"]:
            part_files, base = model_files(model / part, f"pardes-model/{part}")
            files += part_files
            bases.append(base)
    # A base converted as it is keeps its own licence; the vectors and the index are the project's all the same
    if spec.get("derived") is not False and spec.get("license") != OURS["spdx"]:
        sys.exit(f"pardes-model.json names the licence {spec.get('license')}, not {OURS['spdx']}: a model exported "
                 "before 2026-12-07. Export it again (export_onnx.py, joint_model.py)")
    notice = (HERE / "NOTICE.md").read_text("utf-8")
    files.append(("pardes-model/NOTICE.md", HERE / "NOTICE.md"))
    files.append((f"pardes-model/LICENSE-{OURS['copy']}", LICENSES / OURS["copy"]))
    for base in dict.fromkeys(bases):
        if base not in BASES:
            sys.exit(f"{base} has no checked licence: TRAINING_PLAN.md, NOTICE.md and pardes_semantic/bases.py")
        if f"huggingface.co/{base}" not in notice:
            sys.exit(f"NOTICE.md does not credit {base}")
        if BASES[base]["copy"]:
            files.append((f"pardes-model/LICENSE-{BASES[base]['copy']}", LICENSES / BASES[base]["copy"]))
    files += [(f"pardes.vec.lucene/{p.name}", p) for p in sorted(index.iterdir()) if p.is_file() and p.name != "write.lock"]
    return files, list(dict.fromkeys(bases))


class Parts:
    """A write-only stream cut into `<name>.partNN` files of at most PART_BYTES, hashed as they are written."""

    def __init__(self, out: Path):
        self.out = out
        self.size = PART_BYTES
        self.parts: list[list] = []  # [path, size, hash]
        self.file = None

    def _next(self):
        if self.file:
            self.file.close()
        path = self.out / f"{NAME}.part{len(self.parts) + 1:02d}"
        self.parts.append([path, 0, hashlib.sha256()])
        self.file = path.open("wb")

    def write(self, data) -> int:
        view = memoryview(data)
        while view:
            if not self.parts or self.parts[-1][1] == self.size:
                self._next()
            part = self.parts[-1]
            n = min(len(view), self.size - part[1])
            self.file.write(view[:n])
            part[1] += n
            part[2].update(view[:n])
            view = view[n:]
        return len(data)

    def close(self) -> list[dict]:
        self.file.close()
        if len(self.parts) > 1 and self.parts[-1][1] == self.size:
            # Clients without the manifest find a missing last part by its being the only shorter one: as SeforimLibrary
            # does when the bundle is a multiple of the part size, cut it again into parts one byte smaller
            self._resplit(self.size - 1)
        if len(self.parts) == 1:
            # It fits in one file: published whole, as SeforimLibrary does
            whole = self.out / NAME
            self.parts[0][0].rename(whole)
            self.parts[0][0] = whole
        return [{"file": p.name, "size": size, "sha256": h.hexdigest()} for p, size, h in self.parts]

    def _resplit(self, size: int) -> None:
        old = [p for p, _, _ in self.parts]
        for p in old:
            p.rename(p.with_name(p.name + ".old"))
        self.parts, self.file, self.size = [], None, size
        for p in old:
            with p.with_name(p.name + ".old").open("rb") as f:
                while block := f.read(CHUNK):
                    self.write(block)
        self.file.close()
        for p in old:
            p.with_name(p.name + ".old").unlink()


def update_name(base: int) -> str:
    """The update's file for one who holds the pack [base] (efrul/Pardes's SemanticPack.updateBase reads the number)."""
    return f"pardes-semantic.update-from-{base}.tar.zst"


def add_file(tar: tarfile.TarFile, name: str, path: Path) -> int:
    """[path] into [tar] as [name], owned by no one; its size."""
    info = tar.gettarinfo(str(path), arcname=name)
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    with path.open("rb") as f:
        tar.addfile(info, f)
    return info.size


def write_update(out: Path, manifest: dict, files: list[tuple[str, Path]], base: Path) -> dict:
    """The small update that makes the earlier pack unpacked in [base] the pack of [files] and [manifest], written in
    [out]; what the manifest lists of it. Refused when the two differ outside pardes-model/: the index is most of a
    pack, and the app keeps the installed one."""
    info = base / FOLDERS[0] / PACK_INFO
    if not info.is_file():
        sys.exit(f"{info} is missing: an earlier pack as it is installed, or as the release's zips unpack")
    held = json.loads(info.read_text("utf-8"))
    if held["model"] != manifest["model"]:
        sys.exit(f"{base} is a pack of {held['model']}, this one is of {manifest['model']}: no small update")
    if held["pack"] >= manifest["pack"]:
        sys.exit(f"{base} is pack {held['pack']}, not an earlier one than pack {manifest['pack']}")
    theirs = {p.relative_to(base).as_posix(): p for folder in FOLDERS for p in sorted((base / folder).rglob("*"))
              if p.is_file() and p.name not in ("write.lock", PACK_INFO)}
    changed = [(name, path) for name, path in files if name not in theirs or sha256(theirs[name]) != sha256(path)]
    removed = sorted(set(theirs) - {name for name, _ in files})
    outside = [name for name in [name for name, _ in changed] + removed if not name.startswith(FOLDERS[0] + "/")]
    if outside:
        sys.exit(f"{outside[0]} differs from pack {held['pack']}'s: no small update, the index is not the same")
    if not changed and not removed:
        sys.exit(f"Nothing differs from pack {held['pack']}: no update to write")
    described = {"formatVersion": 1, "from": held["pack"],
                 **{key: manifest[key] for key in ("pack", "model", "dimension", "library", "lines")}, "removed": removed}
    path = out / update_name(held["pack"])
    whole = hashlib.sha256()

    class Hashing:
        def __init__(self, file):
            self.file = file

        def write(self, data):
            whole.update(data)
            return self.file.write(data)

    # Small enough for the slowest level
    zstd = zstandard.ZstdCompressor(level=19, threads=-1, write_checksum=True)
    with path.open("wb") as raw, zstd.stream_writer(Hashing(raw), closefd=False) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
            text = (json.dumps(described, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            entry = tarfile.TarInfo(UPDATE_INFO)
            entry.size = len(text)
            tar.addfile(entry, io.BytesIO(text))
            for name, source in changed:
                print(f"{add_file(tar, name, source):>12} {name}")
    for name in removed:
        print(f"{'removed':>12} {name}")
    size = path.stat().st_size
    print(f"{size} bytes -> {path.name}, for one who holds pack {held['pack']}")
    return {"from": held["pack"], "file": path.name, "size": size, "sha256": whole.hexdigest()}


def add_updates(out: Path, manifest: dict, files: list[tuple[str, Path]], bases: list[Path]) -> None:
    """An update from each earlier pack in [bases] written in [out] and listed in [manifest], which is written again;
    an update from a pack it already lists one from is replaced."""
    if not bases:
        return
    for base in bases:
        update = write_update(out, manifest, files, base)
        listed = [u for u in manifest.get("updates", []) if u["from"] != update["from"]]
        manifest["updates"] = sorted(listed + [update], key=lambda u: u["from"])
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")


def verify_updates(folder: Path, manifest: dict, sources: dict[str, Path]) -> None:
    """Each update the manifest lists, as it says: its size and sha256, its description first and for this pack, and
    each of its files a file of the pack's model, as its source."""
    for update in manifest.get("updates", []):
        path = folder / update["file"]
        if path.name != update_name(update["from"]) or not path.is_file():
            sys.exit(f"{update['file']}: not the update from pack {update['from']}, or missing")
        if path.stat().st_size != update["size"] or sha256(path) != update["sha256"]:
            sys.exit(f"{path.name}: its size or sha256 is not the manifest's")
        expected = {key: manifest[key] for key in ("pack", "model", "dimension", "library", "lines")}
        described = None
        names = 0
        with path.open("rb") as raw, tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(raw), mode="r|") as tar:
            for info in tar:
                if described is None:
                    if info.name != UPDATE_INFO:
                        sys.exit(f"{path.name} does not start with {UPDATE_INFO}")
                    described = json.loads(tar.extractfile(info).read().decode("utf-8"))
                    if described["from"] != update["from"] or {key: described.get(key) for key in expected} != expected:
                        sys.exit(f"{path.name} is not described as an update from pack {update['from']} to this pack")
                    continue
                source = sources.get(info.name)
                if source is None or not info.name.startswith(FOLDERS[0] + "/") or info.name in described["removed"]:
                    sys.exit(f"{path.name}: {info.name} is not a file of the pack's model")
                h = hashlib.sha256()
                f = tar.extractfile(info)
                while block := f.read(CHUNK):
                    h.update(block)
                if h.hexdigest() != sha256(source):
                    sys.exit(f"{path.name}: {info.name} differs from {source}")
                names += 1
        if described is None:
            sys.exit(f"{path.name} is empty")
        print(f"{path.name}: {names} file(s) as their sources, {len(described['removed'])} removed, "
              f"for one who holds pack {update['from']}")


def package(args) -> None:
    files, bases = described(args.model, args.index)
    spec = json.loads((args.model / "pardes-model.json").read_text("utf-8"))
    segments = b"".join(p.read_bytes() for p in args.index.glob("segments_*"))
    for value in (spec["id"], args.library.removeprefix("v").split("-")[-1]):
        if value.encode() not in segments:
            sys.exit(f"The index's commit does not name {value}: an index of another model or library release?")
    args.out.mkdir(parents=True, exist_ok=True)
    for old in list(args.out.glob(NAME + "*")):
        old.unlink()
    parts = Parts(args.out)
    whole = hashlib.sha256()

    class Hashing:
        def write(self, data):
            whole.update(data)
            return parts.write(data)

    zstd = zstandard.ZstdCompressor(level=LEVEL, threads=-1, write_checksum=True)
    with zstd.stream_writer(Hashing(), closefd=False) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
            for name, path in files:
                print(f"{add_file(tar, name, path):>12} {name}")
    listed = parts.close()
    size = sum(p["size"] for p in listed)
    manifest = {"formatVersion": 1, "file": NAME, "size": size, "sha256": whole.hexdigest(), "parts": listed,
                "pack": args.pack, "model": spec["id"], "dimension": spec["dimension"],
                "modelFormat": spec.get("format", 1), "bases": bases, "license": OURS["spdx"],
                "library": args.library, "lines": args.lines}
    # A pack whose model brings a passage table says so: the release's notes tell what it gives
    if any(name.endswith("/" + passage_table.FILE_NAME) for name, _ in files):
        manifest["passageTable"] = True
    (args.out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    print(f"{size} bytes in {len(listed)} file(s) -> {args.out}")
    add_updates(args.out, manifest, files, getattr(args, "update_from", None) or [])


def verify(args) -> None:
    manifest = json.loads((args.verify / MANIFEST).read_text("utf-8"))
    whole = hashlib.sha256()

    class Concatenated:
        def __init__(self):
            self.queue = [(args.verify / p["file"], p["size"], p["sha256"]) for p in manifest["parts"]]
            self.file = None
            self.hash = None
            self.expected = None

        def read(self, n=-1):
            while True:
                if self.file is None:
                    if not self.queue:
                        return b""
                    path, size, digest = self.queue.pop(0)
                    if path.stat().st_size != size:
                        sys.exit(f"{path.name}: {path.stat().st_size} bytes, the manifest says {size}")
                    self.file, self.hash, self.expected = path.open("rb"), hashlib.sha256(), (path.name, digest)
                block = self.file.read(n if n and n > 0 else CHUNK)
                if block:
                    self.hash.update(block)
                    whole.update(block)
                    return block
                self.file.close()
                if self.hash.hexdigest() != self.expected[1]:
                    sys.exit(f"{self.expected[0]}: its sha256 is not the manifest's")
                self.file = None

    files = members(args.model, args.index)
    sources = dict(files)
    seen = set()
    raw = Concatenated()
    stream = zstandard.ZstdDecompressor().stream_reader(raw)
    with tarfile.open(fileobj=stream, mode="r|") as tar:
        for info in tar:
            if info.name not in sources:
                sys.exit(f"{info.name} is not a file of the pack")
            h = hashlib.sha256()
            f = tar.extractfile(info)
            while block := f.read(CHUNK):
                h.update(block)
            if h.hexdigest() != sha256(sources[info.name]):
                sys.exit(f"{info.name} differs from {sources[info.name]}")
            seen.add(info.name)
    if seen != set(sources):
        sys.exit(f"Missing from the pack: {sorted(set(sources) - seen)}")
    # The tar ends before the zstd frame does (its checksum) and the last part: read both to their end
    while stream.read(CHUNK):
        pass
    while raw.read(CHUNK):
        pass
    if whole.hexdigest() != manifest["sha256"]:
        sys.exit("The bundle's sha256 is not the manifest's")
    print(f"{len(seen)} files, as their sources; {len(manifest['parts'])} part(s) and the bundle as the manifest says")
    # The bundle is the sources': an update from them is an update to it
    add_updates(args.verify, manifest, files, getattr(args, "update_from", None) or [])
    verify_updates(args.verify, manifest, sources)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True, help="export_onnx.py's folder (pardes-model.json)")
    ap.add_argument("--index", type=Path, required=True, help="VectorIndexBuilder's pardes.vec.lucene")
    ap.add_argument("--library", help="the library release the index was built on (v3-20261012193827)")
    ap.add_argument("--pack", type=int, help="the pack's number, raised for every pack published")
    ap.add_argument("--lines", type=int, default=0, help="the index's vectors")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--verify", type=Path, help="check a packed folder against the model and the index")
    ap.add_argument("--update-from", type=Path, action="append",
                    help="an earlier pack, unpacked as installed: a small update from it is written and listed")
    args = ap.parse_args()
    if args.verify:
        verify(args)
    elif args.out and args.library and args.pack:
        package(args)
    else:
        ap.error("--out, --library and --pack, or --verify")


if __name__ == "__main__":
    main()
