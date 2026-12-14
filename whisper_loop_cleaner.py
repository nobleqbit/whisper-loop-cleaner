#!/usr/bin/env python3
"""whisper-loop-cleaner: remove repetition loops from Whisper transcripts.

Whisper sometimes locks onto one sentence and repeats it for minutes, or for
the rest of the file. This tool finds those loops and keeps one copy.

Rule: a block of 1 to N segments (default N=3) repeated K or more times in a
row (default K=3) is a loop. The first copy is kept and the rest dropped.
Empty segments are dropped too, because loops are often interleaved with
blank segments (A, "", A, "", A).

Accepts Whisper JSON (openai-whisper, mlx-whisper, faster-whisper exports
with a "segments" list), SRT and WebVTT. When cleaning a JSON file, sibling
.txt/.srt/.vtt/.tsv files with the same name are rewritten from the cleaned
segments so every format agrees.

Standard library only. Python 3.10+.
"""
import argparse
import json
import os
import re
import shutil
import sys

__version__ = "0.1.0"

DEFAULT_MIN_REPEATS = 3   # a sentence said twice in a row can be real; 3+ is a loop
DEFAULT_MAX_PERIOD = 3    # also catch A B A B ... and A B C A B C ...
DEFAULT_WARN_SHARE = 0.10  # warn when loops covered more than 10% of the audio

SIBLING_FORMATS = ("txt", "srt", "vtt", "tsv")


# ── core ──────────────────────────────────────────────────────────────────

def norm(text):
    """Compare text loosely: case, punctuation and spacing don't matter."""
    return re.sub(r"[^\w]+", " ", (text or "").lower()).strip()


def collapse(segments, min_repeats=DEFAULT_MIN_REPEATS, max_period=DEFAULT_MAX_PERIOD):
    """Return (kept, dropped). Segments are dicts with at least "text"."""
    if min_repeats < 2:
        raise ValueError("min_repeats must be at least 2")
    dropped = [s for s in segments if not norm(s.get("text"))]
    segs = [s for s in segments if norm(s.get("text"))]
    keys = [norm(s["text"]) for s in segs]
    kept, i = [], 0
    while i < len(segs):
        best_p, best_reps = 0, 1
        for p in range(1, max_period + 1):
            block = keys[i:i + p]
            if len(block) < p:
                break
            reps = 1
            while keys[i + reps * p:i + (reps + 1) * p] == block:
                reps += 1
            if reps >= min_repeats and reps * p > best_reps * best_p:
                best_p, best_reps = p, reps
        if best_p:
            kept.extend(segs[i:i + best_p])
            dropped.extend(segs[i + best_p:i + best_reps * best_p])
            i += best_reps * best_p
        else:
            kept.append(segs[i])
            i += 1
    return kept, dropped


# ── formats ───────────────────────────────────────────────────────────────

def fmt_ts(sec, sep):
    ms = int(round(max(float(sec), 0.0) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return "%02d:%02d:%02d%s%03d" % (h, m, s, sep, ms)


_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


def parse_ts(text):
    m = _TS.match(text.strip())
    if not m:
        raise ValueError("bad timestamp: %r" % text)
    h, mnt, s, frac = m.groups()
    return int(h or 0) * 3600 + int(mnt) * 60 + int(s) + int(frac.ljust(3, "0")) / 1000.0


def parse_cues(text):
    """Parse SRT or WebVTT text into segments. Cue settings are dropped."""
    segs = []
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿"))
    for block in blocks:
        lines = [l for l in block.split("\n") if l.strip()]
        idx = next((k for k, l in enumerate(lines) if "-->" in l), None)
        if idx is None:
            continue  # WEBVTT header, NOTE, STYLE, or junk
        start, end = lines[idx].split("-->", 1)
        segs.append({
            "start": parse_ts(start),
            "end": parse_ts(end.strip().split()[0]),
            "text": "\n".join(lines[idx + 1:]),
        })
    return segs


def render(fmt, segs):
    if fmt == "txt":
        return "".join(s["text"].strip() + "\n" for s in segs)
    if fmt == "srt":
        return "".join("%d\n%s --> %s\n%s\n\n" % (n, fmt_ts(s["start"], ","), fmt_ts(s["end"], ","), s["text"].strip())
                       for n, s in enumerate(segs, 1))
    if fmt == "vtt":
        return "WEBVTT\n\n" + "".join("%s --> %s\n%s\n\n" % (fmt_ts(s["start"], "."), fmt_ts(s["end"], "."), s["text"].strip())
                                      for s in segs)
    if fmt == "tsv":
        return "start\tend\ttext\n" + "".join("%d\t%d\t%s\n" % (round(s["start"] * 1000), round(s["end"] * 1000),
                                                                 s["text"].strip().replace("\t", " ").replace("\n", " "))
                                              for s in segs)
    raise ValueError(fmt)


# ── file handling ─────────────────────────────────────────────────────────

def _write(path, text, backup):
    if backup and not os.path.exists(path + ".orig"):
        shutil.copy2(path, path + ".orig")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def clean_file(path, min_repeats=DEFAULT_MIN_REPEATS, max_period=DEFAULT_MAX_PERIOD,
               dry_run=False, backup=True):
    """Clean one file in place. Returns a result dict."""
    stem, ext = os.path.splitext(path)
    ext = ext.lower().lstrip(".")
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    data = None
    if ext == "json":
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
            raise ValueError("no \"segments\" list (not a Whisper JSON file)")
        segs = data["segments"]
    elif ext in ("srt", "vtt"):
        segs = parse_cues(raw)
    else:
        raise ValueError("unsupported file type .%s (use .json, .srt or .vtt)" % ext)

    kept, dropped = collapse(segs, min_repeats, max_period)
    loops = [s for s in dropped if norm(s.get("text"))]
    total = max((float(s.get("end", 0)) for s in segs), default=0.0)
    loop_sec = sum(max(0.0, float(s.get("end", 0)) - float(s.get("start", 0))) for s in loops)
    result = {
        "path": path, "segments": len(segs), "kept": len(kept),
        "removed_repeats": len(loops), "removed_empty": len(dropped) - len(loops),
        "loop_seconds": loop_sec, "share": (loop_sec / total) if total else 0.0,
        "rewritten": [],
    }
    if not dropped or dry_run:
        return result

    if ext == "json":
        data["segments"] = kept
        if "text" in data:
            data["text"] = "".join(s.get("text", "") for s in kept)
        _write(path, json.dumps(data, ensure_ascii=False), backup)
        result["rewritten"].append(path)
        for fmt in SIBLING_FORMATS:
            sib = "%s.%s" % (stem, fmt)
            if os.path.isfile(sib):
                _write(sib, render(fmt, kept), backup)
                result["rewritten"].append(sib)
    else:
        _write(path, render(ext, kept), backup)
        result["rewritten"].append(path)
    return result


def collect(paths):
    """Expand directories: every Whisper JSON, plus SRT/VTT that have no JSON twin."""
    out = []
    for p in paths:
        if not os.path.isdir(p):
            out.append(p)
            continue
        names = sorted(os.listdir(p))
        stems_with_json = set()
        for n in names:
            if n.lower().endswith(".json"):
                full = os.path.join(p, n)
                try:
                    with open(full, encoding="utf-8") as f:
                        d = json.load(f)
                except (ValueError, OSError):
                    continue
                if isinstance(d, dict) and isinstance(d.get("segments"), list):
                    out.append(full)
                    stems_with_json.add(os.path.splitext(n)[0])
        for n in names:
            stem, ext = os.path.splitext(n)
            if ext.lower() in (".srt", ".vtt") and stem not in stems_with_json:
                out.append(os.path.join(p, n))
    return out


def _mmss(sec):
    sec = int(sec)
    return "%d:%02d" % (sec // 60, sec % 60)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="whisper-loop-clean",
        description="Remove repetition loops (the same line over and over) from Whisper transcripts.")
    ap.add_argument("paths", nargs="+", help="Whisper .json, .srt or .vtt files, or folders containing them")
    ap.add_argument("-n", "--dry-run", action="store_true", help="report what would change, write nothing")
    ap.add_argument("--check", action="store_true",
                    help="like --dry-run, but exit 1 if any loop is found (for scripts and CI)")
    ap.add_argument("--min-repeats", type=int, default=DEFAULT_MIN_REPEATS,
                    help="repeats in a row that count as a loop (default %(default)s)")
    ap.add_argument("--max-period", type=int, default=DEFAULT_MAX_PERIOD,
                    help="longest repeating block, in segments (default %(default)s)")
    ap.add_argument("--warn-share", type=float, default=DEFAULT_WARN_SHARE,
                    help="warn when loops cover more than this share of the audio (default %(default)s)")
    ap.add_argument("--no-backup", action="store_true", help="don't keep a .orig copy of each rewritten file")
    ap.add_argument("-q", "--quiet", action="store_true", help="only print warnings and errors")
    ap.add_argument("--version", action="version", version="%(prog)s " + __version__)
    args = ap.parse_args(argv)
    if args.min_repeats < 2 or args.max_period < 1:
        ap.error("--min-repeats must be >= 2 and --max-period >= 1")

    files = collect(args.paths)
    if not files:
        print("whisper-loop-clean: nothing to clean (no Whisper .json, .srt or .vtt found)", file=sys.stderr)
        return 2
    dry = args.dry_run or args.check
    found = errors = 0
    for path in files:
        try:
            r = clean_file(path, args.min_repeats, args.max_period, dry_run=dry, backup=not args.no_backup)
        except (OSError, ValueError) as e:
            print("%s: error: %s" % (path, e), file=sys.stderr)
            errors += 1
            continue
        changed = r["removed_repeats"] + r["removed_empty"]
        found += r["removed_repeats"]
        if not args.quiet:
            if not changed:
                print("%s: no loops" % path)
            else:
                verb = "would remove" if dry else "removed"
                print("%s: %s %d repeated and %d empty segment(s); %d kept" % (
                    path, verb, r["removed_repeats"], r["removed_empty"], r["kept"]))
                if r["rewritten"] and len(r["rewritten"]) > 1:
                    print("  rewrote: %s" % ", ".join(os.path.basename(x) for x in r["rewritten"]))
        sys.stdout.flush()
        if r["share"] > args.warn_share:
            print("%s: WARNING: loops covered %.0f%% of the audio (%s). Those stretches are missing from the "
                  "transcript; re-run Whisper on them before relying on it." % (path, r["share"] * 100,
                                                                                _mmss(r["loop_seconds"])),
                  file=sys.stderr)
    if errors:
        return 2
    if args.check and found:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
