from pathlib import Path

from clean_mp3.models import RecognizedWord

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"


def transcribe_words(
    source: Path, model_name: str = DEFAULT_MODEL
) -> tuple[list[RecognizedWord], float]:
    try:
        import mlx_whisper
    except ImportError as exc:
        raise RuntimeError(
            "MLX Whisper is not installed. Run `uv sync` in the clean-mp3 project."
        ) from exc

    result = mlx_whisper.transcribe(
        str(source),
        path_or_hf_repo=model_name,
        language="en",
        word_timestamps=True,
    )
    segments = result.get("segments", [])
    words: list[RecognizedWord] = []
    for segment in segments:
        for item in segment.get("words", []):
            confidence_value = item.get("probability", item.get("confidence"))
            words.append(
                RecognizedWord(
                    text=str(item.get("word", item.get("text", ""))).strip(),
                    start=float(item["start"]),
                    end=float(item["end"]),
                    confidence=(
                        None if confidence_value is None else float(confidence_value)
                    ),
                )
            )

    try:
        import soundfile

        duration = float(soundfile.info(str(source)).duration)
    except (ImportError, OSError, RuntimeError, ValueError):
        duration = max((float(segment.get("end", 0.0)) for segment in segments), default=0.0)

    return words, duration
