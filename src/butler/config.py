from pathlib import Path
from pydantic import BaseModel, Field


class ButlerConfig(BaseModel):
    user_timezone: str = Field(
        default="Asia/Manila",
        description="Default timezone for user local time queries.",
    )
    router_model: str = Field(
        default="qwen2.5:3b-instruct",
        description="Fast instruct model used for intent routing and tool selection.",
    )
    chat_model: str = Field(
        default="qwen2.5:3b",
        description="Generation model for final butler conversational responses.",
    )
    places_db_path: Path = Field(
        default=Path("data/places.db"),
        description="Path to SQLite GeoNames places database.",
    )
    kokoro_model_path: Path = Field(
        default=Path("kokoro-v1.0.onnx"),
        description="Path to Kokoro ONNX model weights.",
    )
    voices_path: Path = Field(
        default=Path("voices-v1.0.bin"),
        description="Path to Kokoro binary voice embeddings.",
    )
    default_voice: str = Field(
        default="bm_george",
        description="Default voice profile ID for speech synthesis.",
    )
    enable_voice: bool = Field(
        default=False,
        description="Whether to execute TTS speech synthesis on assistant replies.",
    )


config = ButlerConfig()
