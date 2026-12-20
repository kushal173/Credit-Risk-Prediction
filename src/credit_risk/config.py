"""Configuration for reproducible credit-risk training."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    random_state: int = 42
    test_size: float = 0.20
    validation_size: float = 0.20  # fraction of the non-test partition
    cv_folds: int = 3
    search_iterations: int = 10
    target_column: str = "target"
    output_dir: Path = Path("artifacts")

    def __post_init__(self) -> None:
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size must be between 0 and 1")
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be at least 2")
        if self.search_iterations < 1:
            raise ValueError("search_iterations must be positive")
