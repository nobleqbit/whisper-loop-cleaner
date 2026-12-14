# whisper-loop-cleaner

Whisper sometimes gets stuck: it locks onto one sentence and writes it again and again, for minutes or for the rest of the file. This tool finds those loops, keeps one copy, and warns you when a loop has swallowed a large part of the recording.

```
$ whisper-loop-clean meeting/
meeting/audio.json: removed 578 repeated and 26 empty segment(s); 28 kept
  rewrote: audio.json, audio.txt, audio.srt, audio.vtt, audio.tsv
meeting/audio.json: WARNING: loops covered 80% of the audio (40:39). Those stretches are missing
from the transcript; re-run Whisper on them before relying on it.
```

That example is real. A 51-minute meeting came back from `whisper large-v3` with one sentence repeated 579 times from minute 4 onwards.

- Works with **Whisper JSON** (openai-whisper, mlx-whisper, or any JSON with a `segments` list), **SRT** and **WebVTT**.
- When you clean a JSON file, the `.txt`, `.srt`, `.vtt` and `.tsv` files next to it with the same name are rewritten from the cleaned segments, so all formats match.
- Keeps a `.orig` copy of every file it changes (turn off with `--no-backup`).
- One file, standard library only, Python 3.10+.

## Install

```bash
pip install git+https://github.com/nobleqbit/whisper-loop-cleaner
```

You can also copy `whisper_loop_cleaner.py` into your project; it has no dependencies.

## Use

```bash
whisper-loop-clean audio.json            # clean one transcript (and its .srt/.vtt/.txt/.tsv)
whisper-loop-clean subtitles.srt         # SRT or VTT on their own
whisper-loop-clean transcripts/          # every Whisper JSON in a folder (SRT/VTT without a JSON too)
whisper-loop-clean --dry-run audio.json  # show what would change, write nothing
whisper-loop-clean --check audio.json    # same, but exit 1 if loops are found (for pipelines)
```

| Option | Default | Meaning |
|---|---|---|
| `--min-repeats` | 3 | How many times in a row counts as a loop. Twice is left alone, because people do repeat themselves. |
| `--max-period` | 3 | Longest repeating block, in segments. 3 catches `A A A`, `A B A B A B` and `A B C A B C A B C`. |
| `--warn-share` | 0.10 | Warn when loops covered more than this share of the audio. |
| `--no-backup` | off | Don't keep `.orig` copies. |
| `-q`, `--quiet` | off | Only print warnings and errors. |

Exit codes: `0` success; `1` loops found with `--check`; `2` a file could not be read or isn't a transcript.

From Python:

```python
from whisper_loop_cleaner import collapse
kept, dropped = collapse(result["segments"])   # result = whisper's transcribe() output
```

## How it decides

1. Empty segments are dropped first. Loops are often broken up by blanks (`A, "", A, "", A`), which would otherwise hide them.
2. Text is compared loosely, ignoring case, punctuation and spacing.
3. If a block of 1 to `--max-period` segments repeats `--min-repeats` or more times back to back, the first copy stays and the others go. Where several block lengths match, it removes the longest run.

It only removes exact back-to-back repeats. It won't touch a phrase that comes back later in the recording, or a chorus in a song that has other lines in between.

## What it can't do

A loop doesn't just add junk: Whisper wrote the loop *instead of* what was actually said. Cleaning makes the transcript readable again, but the words from those stretches are gone. That is why the tool warns when loops cover a large share of the audio. In that case re-run Whisper, ideally with the fixes below.

## Preventing loops in the first place

Most loops come from Whisper feeding each 30-second window's text into the next one. Turning that off stops most of them:

```bash
# openai-whisper
whisper audio.mp3 --condition_on_previous_text False

# mlx-whisper
mlx_whisper audio.mp3 --condition-on-previous-text False --hallucination-silence-threshold 2
```

```python
model.transcribe("audio.mp3", condition_on_previous_text=False)
```

The trade-off: an `initial_prompt` (for spelling names and jargon) then only helps the first window. Keep this tool as a safety net after the fix; loops still slip through occasionally.

## License

MIT
