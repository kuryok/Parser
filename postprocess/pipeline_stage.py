from dataclasses import dataclass
from typing import Literal

StageName = Literal[
    "raw_decoded",
    "normalized",
    "tables_converted",
    "ocr_cleaned",
    "cleaned"
]

@dataclass
class PipelineStage:
    text: str
    stage: StageName
