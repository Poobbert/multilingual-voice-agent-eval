"""Project paths and API keys.

Keys come from the environment or from `.env` at the repo root. Our code only asks
whether a key is set; the values stay with the libraries that need them.
"""

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
# Where the keys are read from. The variable points a process, and every process it starts,
# at another file: the tests use it so that none of them ever reads the repo's own .env.
ENV_FILE_VARIABLE = "ASR_EVAL_ENV_FILE"
ENV_FILE: Path = Path(os.environ.get(ENV_FILE_VARIABLE) or PROJECT_ROOT / ".env")
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
DATA_DIR: Path = PROJECT_ROOT / "data"  # gitignored: downloads, audio cache, full manifests
MANIFESTS_DIR: Path = PROJECT_ROOT / "manifests"  # committed: ID lists and the build report
DOCS_DIR: Path = PROJECT_ROOT / "docs"
RESULTS_DIR: Path = PROJECT_ROOT / "results"  # runs/ and experiments/ committed; scratch/ not
MODELS_DIR: Path = DATA_DIR / "models"  # gitignored: pinned model files
ENVS_DIR: Path = PROJECT_ROOT / "envs"  # side environments, each with its own lock


@dataclass(frozen=True)
class KeySpec:
    """An API key the project reads from the environment."""

    name: str
    purpose: str
    needed_from: str | None  # the step that first needs it; None means optional


KEYS: tuple[KeySpec, ...] = (
    KeySpec(
        "HF_TOKEN",
        "the gated Speech-MASSIVE test set on Hugging Face",
        needed_from="the Speech-MASSIVE download",
    ),
    KeySpec(
        "MDC_API_KEY",
        "Common Voice via Mozilla Data Collective",
        needed_from="the Common Voice download",
    ),
    KeySpec(
        "ANTHROPIC_API_KEY",
        "LLM tool calls and the LLM judge",
        needed_from="the planned tool-call stage",
    ),
)


def load_env_file(path: Path | None = None) -> None:
    """Load `.env` (default: ENV_FILE) into os.environ. Variables already set win."""
    load_dotenv(ENV_FILE if path is None else path, override=False)


def key_status(names: Iterable[str], environ: Mapping[str, str]) -> dict[str, bool]:
    """Which keys have a non-blank value. Returns booleans only, never the values."""
    return {name: bool(environ.get(name, "").strip()) for name in names}
