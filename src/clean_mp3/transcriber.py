import math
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

    normalized_words: list[RecognizedWord] = []
    for word in words:
        start = word.start if math.isfinite(word.start) else 0.0
        end = word.end if math.isfinite(word.end) else start
        start = min(max(start, 0.0), duration)
        end = min(max(end, 0.0), duration)
        adjusted = start != word.start or end != word.end
        if end <= start:
            if duration <= 0:
                continue
            adjusted = True
            span = min(0.08, duration)
            center = min(max(start, 0.0), duration)
            start = max(0.0, min(center - span / 2, duration - span))
            end = start + span

        confidence = word.confidence
        if confidence is not None and (
            not math.isfinite(confidence) or not 0 <= confidence <= 1
        ):
            confidence = None
            adjusted = True
        normalized_words.append(
            RecognizedWord(
                word.text,
                start,
                end,
                confidence,
                needs_review=word.needs_review or adjusted,
            )
        )

    return normalized_words, duration
