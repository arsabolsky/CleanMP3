# clean-mp3 CLI manual

`clean-mp3` creates local, no-beep clean edits of MP3 songs. It writes cue files for review, then renders new MP3s without modifying the source tracks.

## Requirements

- Apple Silicon Mac running macOS
- Python 3.12 and [`uv`](https://docs.astral.sh/uv/)
- FFmpeg and ffprobe: `brew install ffmpeg`

From the project directory, install the Python packages and show the command summary:

```sh
uv sync --dev
uv run clean-mp3 --help
```

The first analysis downloads local Whisper and Demucs model weights. After they are cached, analysis and rendering run on the Mac; audio is not uploaded.

## Input files and recursive folders

Both `analyze` and `render` accept one or more MP3 file paths. Add `--recursive` to pass directories and discover MP3 files in those folders and their subfolders:

```sh
uv run clean-mp3 analyze "/path/to/music" \
  --recursive \
  --cues-dir ./clean-mp3-cues
```

You can mix explicit MP3 paths and directories in the same command. Recursive discovery includes files with `.mp3` extensions in any letter case, sorts files by path, and processes overlapping directory inputs only once. Non-MP3 files inside directories are skipped. An explicit file path is passed through as supplied. Directories are not expanded unless `--recursive` is present.

To analyze specific tracks without directory discovery:

```sh
uv run clean-mp3 analyze \
  "/path/to/track one.mp3" \
  "/path/to/track two.mp3" \
  --cues-dir ./clean-mp3-cues
```

## Analyze lyrics

Analysis separates the vocal stem and transcribes it with local Whisper. It writes one cue JSON file per source into the directory supplied with `--cues-dir`:

```sh
uv run clean-mp3 analyze "/path/to/track.mp3" \
  --cues-dir ./clean-mp3-cues
```

The cue filename is based on the resolved source path, so same-named tracks in different folders remain distinct. Built-in explicit terms start selected. To add terms, create a UTF-8 text file with one term per line and pass it with `--terms-file`:

```sh
uv run clean-mp3 analyze "/path/to/track.mp3" \
  --cues-dir ./clean-mp3-cues \
  --terms-file ./my-terms.txt
```

## Review and edit cues

Open the cue JSON in a text editor. Each recognized word has a start and end time in seconds, a confidence score, and a `selected` flag. Change `selected` to `true` or `false` to choose which words to edit. Adjust `start` or `end` when the boundaries need correction. Treat `needs_review: true` as a prompt to check the transcript and timing against the song.

The renderer checks cue times and source identity before editing. Review the cues before rendering; Whisper may miss or mishear sung lyrics.

## Render clean tracks

Render a single track from its cues. The output directory must be separate from the source directory:

```sh
uv run clean-mp3 render "/path/to/track.mp3" \
  --cues-dir ./clean-mp3-cues \
  --output-dir ./clean-mp3-output
```

The default `vocals` mode briefly mutes the vocal stem while leaving accompaniment. Use `--mode mix` to briefly mute the full mix instead:

```sh
uv run clean-mp3 render "/path/to/track.mp3" \
  --cues-dir ./clean-mp3-cues \
  --output-dir ./clean-mp3-output \
  --mode mix
```

To render an entire directory tree, use the same recursive option. Put `--output-dir` outside the scanned music folder so generated MP3s are not discovered as inputs on a later run:

```sh
uv run clean-mp3 render "/path/to/music" \
  --recursive \
  --cues-dir ./clean-mp3-cues \
  --output-dir ./clean-mp3-output
```

For one source file, `--cues /path/to/cues.json` can be used instead of `--cues-dir`. Outputs are named `<track>.clean.mp3`; same-named inputs get a short path hash added. Files with no selected cues are copied unchanged. Each command continues after per-file errors and returns a nonzero exit code if any file failed.

## One-command automatic cleaning

Use `clean` to analyze each input, save cue JSON files, and immediately render tracks whose analysis succeeded:

```sh
uv run clean-mp3 clean "/path/to/music" \
  --recursive \
  --cues-dir ./clean-mp3-cues \
  --output-dir ./clean-mp3-output
```

This command prints per-track progress during analysis and rendering. It does not pause for cue review. It applies the built-in explicit-word list and retains the cue JSON so you can inspect or adjust it afterward. Use `--terms-file` to add terms, `--mode mix` to mute the full mix, or use the separate `analyze` and `render` commands when you want to review cues before rendering.

## Options

Run `uv run clean-mp3 analyze --help`, `uv run clean-mp3 render --help`, or `uv run clean-mp3 clean --help` for command options.

### `analyze`

- `--recursive`: discover MP3 files inside input directories and subdirectories.
- `--cues-dir DIR`: required output directory for cue JSON files.
- `--terms-file FILE`: add explicit terms to the built-in list.
- `--model NAME`: local MLX Whisper model name; defaults to `mlx-community/whisper-large-v3-turbo`.

### `render`

- `--recursive`: discover MP3 files inside input directories and subdirectories.
- `--cues-dir DIR`: use cue files previously created by `analyze`.
- `--cues FILE`: use one cue JSON file for one input MP3.
- `--output-dir DIR`: required output directory for clean MP3 files.
- `--mode vocals|mix`: mute the vocal stem (`vocals`, default) or the full mix (`mix`).

### `clean`

- `--recursive`: discover MP3 files inside input directories and subdirectories.
- `--cues-dir DIR`: required directory for generated cue JSON files.
- `--output-dir DIR`: required directory for clean MP3 files.
- `--terms-file FILE`: add explicit terms to the built-in list.
- `--model NAME`: local MLX Whisper model name.
- `--mode vocals|mix`: mute the vocal stem (`vocals`, default) or the full mix (`mix`).

## Limitations

- The current version handles English lyrics and MP3 files.
- Whisper can miss or mishear lyrics; review all cue files, especially low-confidence entries.
- Vocal separation can leave artifacts on layered or effected voices.
- Muting uses brief silence with short fades; it does not synthesize replacement vocals or insert tones.
