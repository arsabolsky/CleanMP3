# Clean MP3 Design

## Goal

Build a macOS command-line tool that accepts user-selected MP3 files and creates clean edits. Processing should happen locally after model setup. The edit should be as unobtrusive as practical, with no beep effects.

## User workflow

The workflow has two explicit phases so lyric recognition errors can be corrected before audio changes:

1. `clean-mp3 analyze <file-or-files...> --cues-dir <dir>` transcribes the English lyrics locally, detects configured explicit terms, aligns them to timestamps, and writes an editable cue JSON file for each input. The cue file includes the resolved source path, recognized text, start and end times, confidence where available, and whether the cue is selected for censoring. Cue filenames use a stable hash of the resolved source path so same-named tracks do not collide.
2. `clean-mp3 render <file-or-files...> --cues-dir <dir> [--mode vocals|mix]` finds the matching reviewed cue files by resolved source path and writes new MP3s in a separate output directory. A single-file `--cues <cue-file>` override is also available. Rendering never modifies the source file.

The default render mode is `vocals`: separate vocals from the instrumental, mute only selected vocal intervals with short fades, and recombine the tracks. `mix` mutes the selected intervals in the full mix, which is simpler but also briefly mutes the instrumental. Neither mode inserts beeps. Outputs retain the source duration and should preserve available ID3 metadata and embedded artwork where practical. Batch analysis and rendering accept multiple paths. A user-provided term file can extend the built-in English list.

## Processing architecture

- A Python CLI owns argument parsing, validation, cue-file IO, and readable progress/errors.
- A local speech-recognition and word-alignment pipeline produces editable timestamps and flags matches from a built-in English profanity list. Users can provide additional terms. The cue file, rather than an automatic final export, is the human review boundary.
- A local source-separation pipeline produces vocal and instrumental stems for `vocals` mode.
- FFmpeg performs interval muting, short boundary fades, recombination, MP3 encoding, and metadata transfer.
- Model weights are installed or downloaded during setup and reused locally. User audio is not uploaded. The tool explains any one-time model download requirements.

The implementation should isolate transcription/alignment, separation, and rendering behind small Python interfaces so the model or audio backend can be replaced without changing the CLI and cue format.

## Error handling and quality

Song transcription and word boundaries are inherently uncertain. Analysis must preserve confidence/uncertainty information when available and clearly mark low-confidence matches for review. No source is changed during analysis or rendering. Missing or malformed cue data, unreadable MP3s, missing FFmpeg/models, and failed separation should produce actionable per-file errors. In batch runs, one failed input should not prevent other files from completing; the final summary lists successes and failures. A track with no selected cues renders as an unchanged copy with a clear no-cues message.

## Scope

The first version targets English-language MP3 input and MP3 output on macOS, with local model inference, editable cues, `vocals` and `mix` censor modes, and a configurable term list. It does not generate replacement vocals, add beeps, fetch music from a service, or modify the source files. A generated vocal replacement can be evaluated later if silence-based edits are too noticeable.

## Validation

Use unit tests for cue parsing, interval validation, term matching, and audio interval operations. Use a short synthetic audio fixture to verify that each mode preserves duration, applies only selected intervals, and writes valid output. Then manually review cue quality and listen to renders from the user-provided sample directory, comparing both modes and checking for artifacts, metadata retention, and useful failure messages. Sample files are input-only; outputs belong in the project’s ignored local output directory.

## Accepted decisions

- Local-first CLI; the user's Mac is the target runtime.
- The user supplies explicit MP3 paths.
- No beeps. Offer brief silence on the full mix and brief vocal-only silence over the instrumental.
- Vocal-only mode is the default; full-mix mode remains selectable.
- Analysis writes editable cue files, and rendering consumes reviewed cues.
- Audio outputs are new files in a separate directory.
