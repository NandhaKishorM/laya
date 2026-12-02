"""Verify the local checkpoints against the recorded manifest.

    .venv/bin/python verify/checkpoints.py [--models ./models] [--quiet]
    .venv/bin/python verify/checkpoints.py --fetch        # download, then verify
    .venv/bin/python verify/checkpoints.py --record --revision <sha>   # re-pin and re-record

Checks that every checkpoint in `verify/checkpoints.json` is present and that each of the files
it needs to load -- weights, `rl_agent_config.json`, tokenizer, encoder -- hashes to the
recorded sha256, so a truncated download or an upstream change is caught rather than turning
into quietly wrong answers. Exits non-zero on a missing file or a hash mismatch.

The weights' digest is an entry's `bytes`/`sha256`; the files beside them live in its optional
`files` map, which `--record` writes. An entry without that map still verifies its weights and
the presence of the files no checkpoint loads without, and the digests it has no record of are
reported, so they get recorded on a machine that actually holds the weights.

`--fetch` downloads each checkpoint at the manifest's pinned `revision` -- or at `--revision`
when one is given -- so the hashes keep matching when the Hub repo moves on; without it, nothing
is downloaded. A file whose size does not match the manifest is re-downloaded by `--fetch` (a
truncated transfer is repaired, not trusted), as is a checkpoint missing any of the other files
it needs, while a directory that already holds all of them at the right size is left alone.

A mismatch is reported, not hidden: if the weights really did change, the manifest needs
re-recording *and* re-pinning (`--record --revision <sha>`). The hashes and the pin are one
fact, not two: recording new hashes under the old pin does not converge, because the next
`--fetch` on a clean machine downloads that old revision and fails exactly the same way. So
`--record` refuses when any recorded hash moved -- the weights' own or one in its `files` map --
and no `--revision` was given, rather than writing a manifest no download can satisfy.
"""
import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "verify", "checkpoints.json")

# The files a checkpoint needs to load: config, weights, tokenizer and encoder config.
RUNTIME_FILES = ("rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*")

# RUNTIME_FILES split by what a manifest can state ahead of the download. The literal names are
# required of every checkpoint, so their absence is a failure on its own; the globs expand to
# whatever the checkpoint ships, which only a machine holding the weights can enumerate, so
# those are expected exactly as far as an entry's `files` map records them.
REQUIRED_FILES = tuple(name for name in RUNTIME_FILES if "*" not in name)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def runtime_files(dirpath, skip=()):
    """Every file under `dirpath` that RUNTIME_FILES names, as forward-slashed relative paths.

    `--record` records exactly this set, so the manifest covers what `--fetch` downloads and
    nothing more: the `.cache/huggingface` bookkeeping `snapshot_download` leaves behind is not
    part of the checkpoint and must not become part of its recorded identity.
    """
    found = []
    for base, _dirs, names in os.walk(dirpath):
        for name in names:
            rel = os.path.relpath(os.path.join(base, name), dirpath).replace(os.sep, "/")
            if rel not in skip and any(fnmatch.fnmatch(rel, pat) for pat in RUNTIME_FILES):
                found.append(rel)
    return sorted(found)


def missing_files(entry, dirpath, skip=()):
    """Runtime files the manifest expects beside the weights but that are not on disk."""
    want = set(name for name in REQUIRED_FILES if name not in skip)
    want.update(name for name in (entry.get("files") or ()) if name not in skip)
    return sorted(name for name in want if not os.path.exists(os.path.join(dirpath, name)))


def check_extra_files(entry, dirpath):
    """Presence and digest of every runtime file beside the weights.

    A checkpoint is more than its weights, but only the weights used to be hashed, so the
    promise at the top of this file stopped exactly where it mattered most:
    `rl_agent_config.json` carries `temperature`, `temperature_by_options`, `max_len` and
    `head_max_len`, so editing it moves every confidence number and every truncation boundary
    while `model.safetensors` still hashes to the recorded value and the run is reported as
    matching the manifest. A config that is simply absent passed too, and only failed much
    later inside `laya.load` ("does not contain 'rl_agent_config.json'").

    Returns (problems, unrecorded, mismatched). A missing file is a problem, reported with the
    same inline `--fetch` remedy the weights get. An unrecorded digest is not a problem -- an
    older manifest has nothing to compare against until `--record` runs where the weights are.
    """
    problems = ["%s: missing %s (%s) -- fetch it with "
                ".venv/bin/python verify/checkpoints.py --fetch"
                % (entry["name"], name, os.path.join(dirpath, name))
                for name in missing_files(entry, dirpath, skip=(entry["file"],))]
    recorded = entry.get("files") or {}
    if not recorded:
        return problems, runtime_files(dirpath, skip=(entry["file"],)), []
    unrecorded, mismatched = [], []
    for name in sorted(recorded):
        path = os.path.join(dirpath, name)
        if not os.path.exists(path):
            continue                        # already reported above
        want = recorded[name]
        if not want.get("sha256"):
            unrecorded.append(name)         # a name recorded for presence, digest still to come
            continue
        size, digest = os.path.getsize(path), sha256(path)
        if size != want.get("bytes") or digest != want["sha256"]:
            problems.append("%s: %s\n       expected %s (%s bytes)\n       found    %s (%d bytes)"
                            % (entry["name"], path, want["sha256"], want.get("bytes"), digest, size))
            mismatched.append(name)
    return problems, unrecorded, mismatched


def fetch_entry(entry, revision, models_dir):
    """Download one checkpoint at `revision` into the directory its manifest path names.

    A file that is already present is only trusted when its size matches the manifest. The
    point of `--fetch` is to end with a checkpoint the verify pass accepts, and a truncated
    download -- the case the module docstring promises this script catches -- used to be
    skipped by the bare existence check here, so the advice printed on failure ("fetch it
    with --fetch") could never repair it. A wrong-sized file is removed first, because
    `snapshot_download(local_dir=...)` resumes from its own bookkeeping and would otherwise
    keep the file it believes it already wrote.

    The same check covers the other runtime files, because a right-sized `model.safetensors`
    used to vouch for the whole directory: a checkpoint whose `rl_agent_config.json` had been
    deleted was skipped by `--fetch` without a single network call, so the remedy the failure
    banner names could not repair the failure it names it for. Only a wrong-sized weights file
    is deleted -- a missing config does not justify re-downloading 800 MB, and
    `snapshot_download` fills the gap on its own.
    """
    from huggingface_hub import snapshot_download

    dest = os.path.join(models_dir, os.path.dirname(entry["path"]))
    present = os.path.join(dest, entry["file"])
    if os.path.exists(present):
        if os.path.getsize(present) != entry["bytes"]:
            os.remove(present)
        elif not missing_files(entry, dest, skip=(entry["file"],)):
            return dest
    prefix = entry["subfolder"] + "/" if entry["subfolder"] else ""
    snapshot_download(entry["repo"], revision=revision, local_dir=dest,
                      allow_patterns=[prefix + name for name in RUNTIME_FILES])
    if prefix:
        # `local_dir` keeps the repo-relative path, so a subfolder checkpoint arrives nested one
        # level down; flatten it so every checkpoint is <models>/<manifest dir>/model.safetensors.
        nested = os.path.join(dest, entry["subfolder"])
        for name in os.listdir(nested):
            shutil.move(os.path.join(nested, name), os.path.join(dest, name))
        os.rmdir(nested)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--quiet", action="store_true", help="only print problems")
    ap.add_argument("--fetch", action="store_true",
                    help="download each checkpoint at the manifest's pinned revision first")
    ap.add_argument("--record", action="store_true",
                    help="re-record sha256/size for the files on disk (use after a deliberate update)")
    ap.add_argument("--revision", default=None,
                    help="the hub revision these files come from: what --fetch downloads, and the "
                         "pin --record stamps into the manifest alongside the new hashes")
    args = ap.parse_args()

    if args.revision is not None and not args.revision.strip():
        print("--revision needs a hub revision (a commit sha, tag or branch), not an empty string")
        return 2
    revision = args.revision.strip() if args.revision else None

    manifest = json.load(open(MANIFEST))
    if args.fetch:
        os.makedirs(args.models, exist_ok=True)
        for entry in manifest["checkpoints"]:
            dest = fetch_entry(entry, revision or manifest["revision"], args.models)
            if not args.quiet:
                print("   fetched %-16s -> %s" % (entry["name"], dest))

    problems, recorded, moved = [], [], []
    truncated, rewritten, unrecorded = [], [], []
    for entry in manifest["checkpoints"]:
        path = os.path.join(args.models, entry["path"])
        if not os.path.exists(path):
            problems.append("%s: missing (%s) -- fetch it with "
                            ".venv/bin/python verify/checkpoints.py --fetch" % (entry["name"], path))
            continue
        size = os.path.getsize(path)
        digest = sha256(path)
        dirpath = os.path.dirname(path)
        if args.record:
            # A sibling's digest is a hash under the pin exactly as the weights' own is, so a
            # config that changed upstream moves the manifest away from its revision just the
            # same -- and it is the file whose change is silent, the one an entry records
            # precisely because editing it moves every confidence number. A name with no prior
            # digest is not a move: that is the gap `--record` exists to fill on a machine that
            # holds the weights.
            was = entry.get("files") or {}
            files = {name: {"bytes": os.path.getsize(os.path.join(dirpath, name)),
                            "sha256": sha256(os.path.join(dirpath, name))}
                     for name in runtime_files(dirpath, skip=(entry["file"],))}
            if (size != entry["bytes"] or digest != entry["sha256"]
                    or any(name in files and files[name]["sha256"] != before["sha256"]
                           for name, before in was.items())):
                moved.append(entry["name"])
            entry["bytes"], entry["sha256"] = size, digest
            entry["files"] = files
            recorded.append("%s (%d files)" % (entry["name"], 1 + len(entry["files"])))
            # Recording an incomplete checkpoint writes the damage into the manifest as the new
            # truth, the same trap the failure banner below steers truncated weights away from.
            absent = missing_files(entry, dirpath, skip=(entry["file"],))
            if absent:
                print("   WARN %s is missing %s -- recorded without it"
                      % (entry["name"], ", ".join(absent)))
            continue
        extra, entry_unrecorded, mismatched = check_extra_files(entry, dirpath)
        problems.extend(extra)
        if entry_unrecorded:
            unrecorded.append("%s (%d)" % (entry["name"], len(entry_unrecorded)))
        ok = size == entry["bytes"] and digest == entry["sha256"]
        if not ok:
            problems.append("%s: %s\n       expected %s (%d bytes)\n       found    %s (%d bytes)"
                            % (entry["name"], path, entry["sha256"], entry["bytes"], digest, size))
            # The two causes need opposite remedies: a wrong size is an incomplete download,
            # repaired by re-fetching, while identical bytes and a different hash is content
            # that changed under a pinned revision. The old advice told both cases to
            # `--record`, which for a truncated file means writing the truncation into the
            # manifest as the new truth.
            (truncated if size != entry["bytes"] else rewritten).append(entry["name"])
        if mismatched and entry["name"] not in rewritten:
            # Same remedy as an equal-sized weights change: review, then re-record.
            rewritten.append(entry["name"])
        if ok and not extra and not args.quiet:
            print("   OK   %-16s %-34s %8.1f MB  %s"
                  % (entry["name"], entry["encoder"] + " ctx=" + str(entry["context"]),
                     size / 1e6, digest[:16]))

    if args.record:
        # A hash and the pin it was measured at are one fact. `--fetch` always downloads at the
        # pin, so the only way to hold files that hash differently is a download from somewhere
        # else -- and recording those hashes under the old pin leaves a manifest that no
        # `--fetch` can satisfy: the next clean machine downloads the old revision and fails the
        # same way, which sends the reader back to `--record`. Refusing is the choice rather
        # than warning because the failure it prevents is both silent and deferred -- it lands
        # on someone else's machine, long after the line it would have printed scrolled past --
        # while the cost of refusing is one re-run with one more flag. Passing the current pin
        # to `--revision` is the escape hatch for the case where the pin really is right and
        # only the manifest was wrong.
        if revision:
            manifest["revision"] = revision
        elif moved:
            print("refusing to record %s: the file(s) on disk hash differently than the manifest "
                  "records, and no --revision was given, so the new hashes would be written under "
                  "the old pin %s.\n   .venv/bin/python verify/checkpoints.py --record --revision "
                  "<sha>   # the revision these files came from\n   Pass the current pin to assert "
                  "it is still right." % (", ".join(moved), manifest["revision"][:12]))
            return 1
        json.dump(manifest, open(MANIFEST, "w"), indent=2)
        open(MANIFEST, "a").write("\n")
        print("re-recorded: %s (hub revision %s)" % (", ".join(recorded), manifest["revision"][:12]))
        return 0

    if unrecorded and not args.quiet:
        # Not a failure: an entry written before `files` existed has no digest to compare
        # against, and inventing one here would be worse than saying so. Presence is still
        # enforced, and `--record` closes the gap where the weights actually live.
        print("\nNo recorded digest for the files beside the weights (%s)."
              "\nThey are checked for presence only. Record them with:"
              "\n   .venv/bin/python verify/checkpoints.py --record" % ", ".join(unrecorded))

    if problems:
        print("\n%d checkpoint problem(s):" % len(problems))
        for p in problems:
            print("   FAIL " + p)
        if truncated:
            print("\nA size mismatch means the file is incomplete or was replaced (%s):"
                  "\n   .venv/bin/python verify/checkpoints.py --fetch   "
                  "# re-downloads at the pinned revision" % ", ".join(truncated))
        if rewritten:
            print("\nIf the upstream hub revision really moved (%s), review the files and "
                  "re-record with:\n   .venv/bin/python verify/checkpoints.py --record "
                  "--revision <sha>   # the revision the files on disk came from"
                  % ", ".join(rewritten))
        return 1
    if not args.quiet:
        print("\n   all %d checkpoints match the manifest (hub revision %s)"
              % (len(manifest["checkpoints"]), manifest["revision"][:12]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
