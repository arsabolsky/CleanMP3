import math
import tempfile
from pathlib import Path

import soundfile

from clean_mp3.models import RecognizedWord
from clean_mp3.separator import separate_stems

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

    vocals, _, sample_rate = separate_stems(source)
    if sample_rate <= 0:
        raise RuntimeError("vocal separator returned an invalid sample rate")
    with tempfile.TemporaryDirectory(prefix="clean-mp3-vocals-") as temp_dir:
        vocal_path = Path(temp_dir) / "vocals.wav"
        soundfile.write(vocal_path, vocals, sample_rate)
        result = mlx_whisper.transcribe(
            str(vocal_path),
            path_or_hf_repo=model_name,
            language="en",
            word_timestamps=True,
            condition_on_previous_text=False,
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
