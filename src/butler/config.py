import tomllib
from pathlib import Path
from pydantic import BaseModel


class Settings(BaseModel):
    default_location: str
    default_timezone: str


def load_settings(path: Path = Path("config.toml")) -> Settings:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing '{path}'. Copy 'config.example.toml' to '{path}' and fill in your values."
        )
    with path.open("rb") as f:
        return Settings.model_validate(tomllib.load(f))


settings = load_settings()
