"""Pinned model files: where they live, which are missing, fetching them.

A model is pinned like a dataset: a commit, and each file's size and digest in
`configs/models.yaml`. The files go to `data/models/<repo>/<revision>/` through the same
verified, resumable download the datasets use, with the same disk guard. Every repo is
public, so no token is sent. A run loads from that folder with the Hugging Face libraries
offline: what decodes is what was verified.
"""

from pathlib import Path

from asr_eval.config import PinnedModel, RemoteFile
from asr_eval.data.download import (
    Http,
    Log,
    Mirrors,
    download,
    hf_url,
    is_verified,
    marker_path,
    part_path,
    verify,
)
from asr_eval.diskspace import DEFAULT_GUARD, SpaceGuard
from asr_eval.runs import RunError


class ModelMissing(RunError):
    """A run needs model files that are not on disk yet."""


def model_dir(models_dir: Path, spec: PinnedModel) -> Path:
    return models_dir / spec.repo_id / spec.revision


def missing_files(models_dir: Path, spec: PinnedModel) -> list[RemoteFile]:
    """The pinned files that are not downloaded and verified yet."""
    folder = model_dir(models_dir, spec)
    return [remote for remote in spec.files if not is_verified(folder / remote.path, remote)]


def require_model(models_dir: Path, name: str, spec: PinnedModel, log: Log = print) -> Path:
    """The model's folder, checked: every pinned file hashed again, and nothing else there.

    A download's marker says a file was right once. Before a load the bytes are hashed
    again, so what decodes is what the config pins and not what has since been put in its
    place. A file the config does not list is refused as well: a library may pick it up.
    """
    missing = missing_files(models_dir, spec)
    if missing:
        raise ModelMissing(
            f"{name}: {len(missing)} of {len(spec.files)} pinned files are not on disk"
            f" ({sum(remote.size for remote in missing) / 1e9:.2f} GB to download). Run"
            f" `uv run asr-eval models fetch {name}`"
        )
    folder = model_dir(models_dir, spec)
    for remote in spec.files:
        problem = verify(folder / remote.path, remote)
        if problem:
            raise ModelMissing(
                f"{name}: {remote.path} is not the pinned file ({problem}). Delete it and run"
                f" `uv run asr-eval models fetch {name}`"
            )
    pinned = {remote.path for remote in spec.files}
    allowed = pinned | {
        marker_path(folder / path).relative_to(folder).as_posix() for path in pinned
    }
    extra = sorted(
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file() and path.relative_to(folder).as_posix() not in allowed
    )
    if extra:
        raise ModelMissing(
            f"{name}: {folder} holds files that configs/models.yaml does not pin: {extra[:5]}."
            " Remove them: a load could pick them up."
        )
    log(f"{name}: {len(spec.files)} pinned files hashed again, {spec.download_bytes / 1e9:.2f} GB")
    return folder


def fetch_model(
    name: str,
    spec: PinnedModel,
    models_dir: Path,
    *,
    http: Http,
    log: Log,
    guard: SpaceGuard = DEFAULT_GUARD,
) -> Path:
    """Download and verify the model's missing files. Rerun to resume."""
    folder = model_dir(models_dir, spec)
    missing = missing_files(models_dir, spec)
    if not missing:
        log(f"{name}: all {len(spec.files)} files are downloaded and verified")
        return folder
    # One check for the whole model before the first request; each file checks again.
    have = sum(
        part.stat().st_size
        for remote in missing
        if (part := part_path(folder / remote.path)).exists()
    )
    need = sum(remote.size for remote in missing) - have
    log(guard.require(max(need, 0), models_dir, f"fetching {name}"))
    for remote in missing:
        url = hf_url(spec.repo_id, spec.revision, remote.path, model=True)
        download(folder / remote.path, remote, Mirrors([url]), http=http, log=log, guard=guard)
    return folder
