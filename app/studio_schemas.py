import uuid
from datetime import date, datetime
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

Intensity = Literal["low", "moderate", "high"]
ExerciseKind = Literal["asana", "breathing", "meditation", "relaxation"]
ExerciseLevel = Literal["beginner", "intermediate", "advanced"]
Tag = Annotated[
    str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1, max_length=60)
]
SmallText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class ExerciseSettings(BaseModel):
    id: uuid.UUID
    title: SmallText
    group: Tag
    intensity: Intensity
    tags: list[Tag] = Field(min_length=1, max_length=20)
    kind: ExerciseKind = "asana"
    level: ExerciseLevel = "beginner"
    english_name: str = Field(default="", max_length=160)
    sanskrit_name: str = Field(default="", max_length=160)
    technique: str = Field(default="", max_length=4000)
    props: list[SmallText] = Field(default_factory=list, max_length=10)


class StudioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    search_backend: Literal["keywords", "pgvector", "faiss"] = "pgvector"
    llm_provider: Literal["none", "ollama"] = "none"
    llm_model: str = Field(default="", max_length=120, pattern=r"^[a-zA-Z0-9._:/-]*$")
    agent: Literal["tutor", "summary"] = "tutor"
    context_tokens: int = Field(default=4096, ge=2048, le=16384)
    max_output_tokens: int = Field(default=512, ge=64, le=2048)
    monthly_token_limit: int = Field(default=100_000, ge=0, le=100_000_000)
    teacher_health_access: bool = False
    timezone: str = Field(default="Europe/Moscow", max_length=80)
    exercises: list[ExerciseSettings] = Field(default_factory=list, max_length=200)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ValueError, ZoneInfoNotFoundError) as error:
            raise ValueError("Choose a valid IANA timezone") from error
        return value

    @model_validator(mode="after")
    def validate_settings(self):
        if self.llm_provider == "ollama" and not self.llm_model:
            raise ValueError("Select an Ollama model")
        if self.context_tokens < self.max_output_tokens + 1024:
            raise ValueError("The context must leave at least 1024 tokens for the prompt")
        if len({exercise.id for exercise in self.exercises}) != len(self.exercises):
            raise ValueError("Exercise identifiers must be unique")
        return self


class StudioSettingsUpdate(BaseModel):
    version: int = Field(ge=0)
    config: StudioConfig


class TokenUsage(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0


class StudioSettingsRead(StudioSettingsUpdate):
    month: date
    usage: TokenUsage


class StudioAiModels(BaseModel):
    ollama_available: bool
    models: list[str]
    faiss_available: bool
    embedding_model: str


class StudentHealthDetails(BaseModel):
    conditions: list[SmallText] = Field(default_factory=list, max_length=40)
    review_level: Literal["pending", "standard", "adapted", "hold"] = "pending"
    max_intensity: Intensity = "low"
    blocked_tags: list[Tag] = Field(default_factory=list, max_length=30)


class StudentHealthUpdate(StudentHealthDetails):
    version: uuid.UUID | None = None
    consent: Literal[True]


class StudentHealthRead(StudentHealthDetails):
    version: uuid.UUID
    consent_recorded_at: datetime
    consent_version: str
    updated_at: datetime


class HealthAuditRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    actor_id: uuid.UUID | None
    actor_name: str | None
    action: str
    created_at: datetime


class HealthExerciseCheck(BaseModel):
    exercise_ids: list[uuid.UUID] = Field(min_length=1, max_length=50)


class HealthExerciseResult(BaseModel):
    id: uuid.UUID
    status: Literal["blocked", "no_conflict"]
    reasons: list[str]
    alternatives: list[ExerciseSettings] = Field(default_factory=list)


class HealthStudioRead(BaseModel):
    can_edit: bool
    profile: StudentHealthRead | None
    exercises: list[ExerciseSettings]
