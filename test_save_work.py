"""save_work.py without Kaggle: a file given through a symbolic link goes up as the file itself, a file the dataset does
not list after the upload is an error, an archive is found by the folder Kaggle unpacks it into, and a user's data is
refused.

    python test_save_work.py      (or pytest)
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import save_work as w  # noqa: E402


class Kaggle:
    """save_work's calls to Kaggle, answered here: the dataset lists the files of the folder last uploaded, as the CLI
    uploads them (a link that leads nowhere is skipped without a word), but for those named in [drops]."""

    def __init__(self, root: Path, drops: tuple[str, ...] = ()):
        self.root, self.drops, self.files = root, drops, []

    def __enter__(self):
        self.old = (w.MIRROR, w.exists, w.kaggle, w.remote_files, w.user, w.time.sleep)
        w.MIRROR = self.root / "mirror"
        w.exists = lambda: True
        w.kaggle = self.call
        w.remote_files = lambda: list(self.files)
        w.user = lambda: "someone"
        w.time.sleep = lambda seconds: None
        return self

    def __exit__(self, *error):
        w.MIRROR, w.exists, w.kaggle, w.remote_files, w.user, w.time.sleep = self.old

    def call(self, *args: str, capture: bool = False) -> str:
        if args[:2] == ("datasets", "version"):
            folder = Path(args[args.index("-p") + 1])
            self.files = sorted(p.name for p in folder.iterdir()
                                if p.is_file() and p.name != "dataset-metadata.json" and p.name not in self.drops)
        return ""


def refused(paths: list[Path]) -> str:
    try:
        w.save(paths, "x-", "what they are")
    except SystemExit as e:
        return str(e)
    return ""


def test_a_file_given_through_a_symbolic_link_goes_up_as_the_file():
    with tempfile.TemporaryDirectory() as t, Kaggle(Path(t)) as kaggle:
        real = Path(t) / "out" / "ranks.json"
        real.parent.mkdir()
        real.write_text('{"a": [1, 2]}', "utf-8")
        link = Path(t) / "stage" / "named.json"
        link.parent.mkdir()
        link.symlink_to("../out/ranks.json")   # relative: from the mirror it leads nowhere
        w.save([link], "x-", "what they are")
        saved = w.MIRROR / "x-named.json"
        assert saved.is_file() and not saved.is_symlink() and saved.read_text("utf-8") == '{"a": [1, 2]}'
        assert kaggle.files == [w.MANIFEST, "x-named.json"]
        row = (w.MIRROR / w.MANIFEST).read_text("utf-8").splitlines()[1].split("\t")
        assert (row[0], row[1], row[4]) == ("x-named.json", "13", "what they are")
        assert not (w.MIRROR / "dataset-metadata.json").exists()


def test_a_file_the_dataset_does_not_list_after_the_upload_is_an_error():
    with tempfile.TemporaryDirectory() as t, Kaggle(Path(t), drops=("x-b.json",)):
        for name in ("a.json", "b.json"):
            (Path(t) / name).write_text("{}", "utf-8")
        assert refused([Path(t) / "a.json", Path(t) / "b.json"]) == "Uploaded, and the dataset does not list: x-b.json"


def test_an_archive_is_found_by_the_folder_kaggle_unpacks_it_into():
    names = ["a.json", "held-out-places/x.npz"]
    assert w.listed("a.json", names) and w.listed("held-out-places.tar", names)
    assert not w.listed("b.json", names) and not w.listed("other.tar", names)


def test_a_users_data_is_refused():
    with tempfile.TemporaryDirectory() as t, Kaggle(Path(t)) as kaggle:
        package = Path(t) / "feedback-inbox" / "package.json"
        package.parent.mkdir()
        package.write_text("{}", "utf-8")
        assert "is a user's data" in refused([package])
        assert kaggle.files == [] and not w.MIRROR.exists()


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
