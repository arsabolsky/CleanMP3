# clean-mp3

`clean-mp3` is a local-first macOS command-line tool for making reviewed, no-beep clean edits of MP3 songs. It transcribes the specific files you pass in, writes editable word cues, and then renders a new MP3 from the cues you approved. It never changes the source MP3.

The default `vocals` mode briefly mutes the vocal stem and leaves the accompaniment playing. Use `mix` to briefly mute the full song. Both modes apply short fades around muted intervals to reduce clicks. Song recognition and source separation can still make mistakes, so review the cue JSON before rendering.

## Requirements and installation

- Apple Silicon Mac running macOS (MLX model inference is the target).
- Python 3.12 and [`uv`](https://docs.astral.sh/uv/).
- FFmpeg and ffprobe: `brew install ffmpeg`.

From this project directory:

```sh
uv sync --dev
uv run clean-mp3 --help
```

See [the CLI manual](docs/MANUAL.md) for installation, recursive batch processing, cue review, and rendering instructions.

For a one-command analyze-and-render pass, run `clean-mp3 clean`. It prints per-track progress during analysis and rendering, and renders immediately using the built-in explicit-word list; it does not pause for review.

```sh
uv run clean-mp3 clean "/path/to/music" \
  --recursive \
  --cues-dir ./clean-mp3-cues \
  --output-dir ./clean-mp3-output
```

The first model run needs an internet connection to download model weights. After weights are cached, transcription and separation run locally. The application does not upload audio. Analysis separates vocals with Demucs MLX's `htdemucs` model before transcribing with `mlx-community/whisper-large-v3-turbo`; rendering also uses the Demucs model. The model packages use their normal Hugging Face caches.

## Analyze explicit MP3s

Pass one or more paths. The tool writes one cue JSON file per resolved source path into the directory you choose:

```sh
uv run clean-mp3 analyze \
  "/path/to/track one.mp3" \
  "/path/to/track two.mp3" \
  --cues-dir ./clean-mp3-cues
```

To analyze every MP3 below a folder, use `--recursive`:

```sh
uv run clean-mp3 analyze "/Users/arsabolsky/Soulseek Downloads/complete" \
  --recursive \
  --cues-dir ./clean-mp3-cues
```

The cue filenames are SHA-256 hashes of the resolved source paths, so identically named songs in separate album folders remain distinct. Analysis keeps every recognized word and its timing/confidence. Terms from `src/clean_mp3/data/explicit_terms.txt` start selected; low-confidence matches and matches without confidence are marked `needs_review`.

You can add terms with a UTF-8 text file containing one term per line. Matching uses complete normalized words, so a short term does not match inside a longer word:

```sh
uv run clean-mp3 analyze "/path/to/track.mp3" \
  --cues-dir ./clean-mp3-cues \
  --terms-file ./my-terms.txt
```

## Review and edit cues

Open the cue JSON file in a text editor. Set `selected` to `true` or `false` for each recognized word. Adjust `start` and `end` in seconds when the word boundary needs correction. The renderer rejects negative, reversed, non-finite, or out-of-track cue times and cues tied to a different source path.

Example cue:

```json
{
  "text": "example",
  "start": 12.34,
  "end": 12.71,
  "confidence": 0.82,
  "selected": true,
  "needs_review": false
}
```

## Render clean MP3s

Render all reviewed cues that match the input paths. Choose an output directory separate from your originals:

```sh
uv run clean-mp3 render \
  "/path/to/track one.mp3" \
  "/path/to/track two.mp3" \
  --cues-dir ./clean-mp3-cues \
  --output-dir ./clean-mp3-output
```

Vocal-only muting is the default. Use `--mode mix` to mute the whole mix during selected words:

```sh
uv run clean-mp3 render "/path/to/track.mp3" \
  --cues-dir ./clean-mp3-cues \
  --output-dir ./clean-mp3-output \
  --mode mix
```

For one input, you can point directly at a cue file with `--cues /path/to/cues.json` instead of `--cues-dir`. Outputs are named `<track>.clean.mp3`; same-named tracks get a short path hash added. If a track has no selected words, it is copied unchanged and the command says so. Output encoding maps source metadata and embedded artwork when FFmpeg can carry them over.

Both commands continue after an individual file fails and finish with a success/failure summary. Any failures cause a nonzero exit status.

## Limitations

- The initial version is for English lyrics and MP3 input/output.
- Whisper can miss or mishear singing, and word boundaries need review.
- Vocal separation can leave artifacts, especially on layered or effected voices. `mix` is simpler but briefly removes the instrumental too.
- Muting uses brief silence with 25 ms padding and 10 ms fades. It does not synthesize replacement vocals or insert tones.
- The first setup needs network access to download Python packages and model weights. `uv.lock` pins the Python dependencies.

## Validation status

Unit tests cover cue validation, term matching, timestamp repair, audio intervals, FFmpeg argument handling, both render modes with a fake separator, per-file failures, no-cue copies, and source preservation. The full suite passed on the project Python 3.12 environment.

The supplied `03 HOLD MY LIQUOR.mp3` sample exposed a miss in direct-mix analysis: Whisper returned incorrect chorus words and unusable timestamps. Analysis now runs Whisper on the separated vocal stem with previous-text conditioning disabled. The corrected pass produced 205 word entries, selected 11 explicit-word cues, and marked 13 entries for review. The vocals-only rendered MP3 decodes successfully, matches the 107.664-second source duration, and retains its title tag. The cue output still warrants listening review, especially entries marked `needs_review`.
