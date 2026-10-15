from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class RecognizedWord:
    text: str
    start: float
    end: float
    confidence: float | None
    needs_review: bool = False


@dataclass(frozen=True)
class WordCue:
    text: str
    start: float
    end: float
    confidence: float | None
    selected: bool
    needs_review: bool


@dataclass(frozen=True)
class CueDocument:
    source_path: str
    source_sha256: str
    duration: float
    model: str
    words: list[WordCue]


@dataclass
class BatchResult:
    successes: list[Path] = field(default_factory=list)
    failures: list[tuple[Path, str]] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return int(bool(self.failures))
