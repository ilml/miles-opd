"""Expose the teacher after 5 updates without moving Phase 1's live checkpoint tracker."""
import argparse
from pathlib import Path


def pin(root):
    teacher = root / "teacher"
    tracker = "latest_checkpointed_iteration.txt"
    if int((teacher / tracker).read_text()) < 4:
        raise RuntimeError("The fifth update has not been published")
    ckpt = teacher / "iter_0000004"
    if not all((ckpt / name).is_file() for name in (".metadata", "metadata.json", "__0_0.distcp")):
        raise RuntimeError("Missing checkpoint metadata")
    dest = root / "teacher-step5"
    dest.mkdir(exist_ok=True)
    link = dest / ckpt.name
    if not link.is_symlink():
        link.symlink_to("../teacher/" + ckpt.name, target_is_directory=True)
    if not link.samefile(ckpt):
        raise RuntimeError("Unexpected link destination")
    if not (dest / tracker).exists():
        with (dest / tracker).open("x") as f:
            f.write("4")
    assert (dest / tracker).read_text().strip() == "4"
    print(dest, "->", ckpt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/storage/miles-opd"))
    pin(parser.parse_args().root)
