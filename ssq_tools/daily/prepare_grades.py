"""Prepare the SSQ ledger inside the existing morning pass. No credentials or pushes."""
import argparse
from datetime import datetime
from hashlib import sha1
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (HERE, HERE.parent, HERE.parent.parent)]
from recap import recap
from ssq_morning import run
from ssq_official import morning_fetcher
from ssq_store import CT, dump, local_results

BRANCH = "launch/2026-warlord-readiness"
REMOTE = "https://github.com/spillja89/Warlord-NHL-Prop-Tool.git"


def blob(data):
    return sha1(b"blob %d\0" % len(data) + data).hexdigest()


def snapshot(repo, head, root):
    """Read from a pinned commit. Never check out or modify published tickets."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    if git("rev-parse", "HEAD").decode().strip() != head:
        raise ValueError("Preview branch moved before SSQ staging")
    tree = {}
    for line in git("ls-tree", "-r", head, "--", "ssq").decode().splitlines():
        meta, path = line.split("\t", 1)
        if re.fullmatch(r"ssq/(locks|reports)/\d{4}-\d{2}-\d{2}\.json", path):
            tree[path] = meta.split()[2]
    if not tree:
        raise ValueError("No published SSQ locks or reports")
    root.mkdir()
    original = git("show", head + ":ssq/results.json")
    (root / "results.json").write_bytes(original)
    saved = json.loads(original)
    # Reuse only exact, byte-verified historical documents.
    for path, sha in tree.items():
        _, folder, name = path.split("/")
        entries = saved.get("slates" if folder == "locks" else "reports", {})
        prior = entries.get(name[:-5])
        body = dump(prior["lock"]).encode() if prior else b""
        if blob(body) != sha:
            body = git("show", head + ":" + path)
        if blob(body) != sha:
            raise ValueError(f"Unverified pregame file {path}")
        dest = root / folder / name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(body)

    stamps = {}
    for line in git("log", "--format=stamp:%cI", "--name-only", head, "--",
                    "ssq/locks", "ssq/reports").decode().splitlines():
        if line.startswith("stamp:"):
            stamp = line[6:]
        elif line in tree:
            if line in stamps:
                raise ValueError(f"Multiple publications of {line}")
            stamps[line] = stamp
    if stamps.keys() != tree.keys():
        raise ValueError("Missing SSQ publication history")
    return lambda p: stamps["ssq/" + p.relative_to(root).as_posix()]


def prepare(root, head, today, published, fetch=None):
    before = (root / "results.json").read_bytes()
    prior = local_results(root)
    recap(prior, root)
    errors = run(root, today, fetch or morning_fetcher(), published, once=True)
    data = local_results(root)
    summary = recap(data, root)
    after = (root / "results.json").read_bytes()
    if any(day >= today.isoformat() for key in ("slates", "reports") for day in data.get(key, {})):
        raise ValueError("Unexpected current or future SSQ results")
    if errors:
        raise ValueError("Incomplete SSQ verification. Do not publish this candidate.")
    manifest = dict(head=head, date=today.isoformat(), before=blob(before), after=blob(after),
                    changed=before != after, through=max(data["slates"], default=None))
    (root.parent / "recap.json").write_text(dump(summary), encoding="utf8")
    (root.parent / "verified.json").write_text(dump(manifest), encoding="utf8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", args.head):
        parser.error("Provide the full preview commit ID")
    today = datetime.now(CT).date()
    args.out.mkdir(parents=True, exist_ok=False)
    repo, root = args.out / "history", args.out / "ssq"
    subprocess.run(["git", "clone", "--no-checkout", "--no-tags", "--single-branch",
                    "--filter=blob:none", "--branch", BRANCH, REMOTE, str(repo)], check=True)
    stamps = snapshot(repo, args.head, root)
    print(dump(prepare(root, args.head, today, stamps)))

