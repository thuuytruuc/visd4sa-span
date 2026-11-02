"""End-to-end inference shared by evaluation and the web demo (spec §5.6)."""
from typing import Literal


def predict(text: str, system: Literal["ml", "dl"] = "ml") -> list[list]:
    """Return spans in dataset format: [[start, end, "ASPECT#POLARITY"], ...]."""
    raise NotImplementedError
