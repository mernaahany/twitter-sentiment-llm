from typing import List, Literal, Annotated
from pydantic import BaseModel, Field, confloat, conint
from pydantic.types import StringConstraints
from typing import Optional

SentimentLabel = Literal["positive", "negative", "neutral", "mixed"]
ToxicityLabel = Literal["none", "low", "medium", "high"]


LangTag = Literal["en", "ar", "ar-EG"]

AspectName = Annotated[str, StringConstraints(min_length=1, max_length=40)]
EvidenceText = Annotated[str, StringConstraints(min_length=1, max_length=80)]
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=220)]


Confidence = Annotated[float, Field(ge=0.0, le=1.0)]
Intensity = Annotated[int, Field(ge=0, le=5)]


class Aspect(BaseModel):
    aspect: AspectName
    sentiment: SentimentLabel
    evidence: List[EvidenceText] = Field(default_factory=list, max_length=3)

class Flags(BaseModel):
    sarcasm_possible: bool = False
    toxicity: ToxicityLabel = "none"
    language: LangTag

class SentimentOutput(BaseModel):
    sentiment: SentimentLabel
    confidence: Confidence = 0.0
    intensity: Intensity = 0
    aspects: List[Aspect] = Field(default_factory=list, max_length=5)
    explanation: ShortText
    reasoning: Optional[ShortText] = None
    flags: Flags
    summary: ShortText

