"""Protected research infrastructure (ATLAS_MASTER_SPEC.md V2.0.9).

What no autonomous component may write to: the language model, any code it
proposes, a research engine, a scheduler. They propose and analyse; these
files decide what a trade costs, what counts as evidence, which years may be
read and what has been tried, and they change only by an owner decision
recorded in the spec and the decision log.

An autonomous component writes in one place, `research/sandbox/`, and reaches
everything else through the functions that own it: the screen for a variant,
`record_experiment` for a preliminary experiment, the research memory for a
finding. `assert_research_writable` is the check a sandbox runs on every path
before it opens it for writing.

Coding agents working for the owner (Cursor, Claude) are not autonomous
components in this sense, but the same list tells them what needs the owner's
approval and a spec version before it is edited. `AGENTS.md` says so.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[2]

# Paths relative to the repository root, with forward slashes. "dir/**" is everything under dir.
PROTECTED = (
    # The rules
    "ATLAS_MASTER_SPEC.md",
    "UPGRADE.md",
    "AGENTS.md",
    "CLAUDE.md",
    "docs/**",
    "configs/**",
    # Execution, costs, scoring, gates, the split of the years, the counts
    "atlas/atlas_core/**",
    "atlas/execution/**",
    "atlas/validation/**",
    "atlas/local_research/screen.py",
    "atlas/local_research/evaluate.py",
    "atlas/local_research/book.py",
    "atlas/local_research/ledger.py",
    "atlas/local_research/dsl.py",
    # The research engine: what a relationship test is, when a strategy may be built, what memory keeps
    "atlas/research_engine/**",
    # Data acquisition, order interface, registry, command line, secrets
    "atlas/data/**",
    "atlas/deployment/**",
    "atlas/registry/**",
    "atlas/cli.py",
    "atlas/secrets.py",
    ".env",
    ".env.*",
    # Tests and what runs them
    "tests/**",
    ".github/**",
    "pyproject.toml",
    "requirements/**",
    "scripts/**",
    # Historical data and the financing schedule
    "data/**",
    # The record of what has been tried and what has been looked at
    "research/screen/screen_log.jsonl",
    "research/screen/experiments.jsonl",
    "research/screen/auto_index*.jsonl",
    "research/screen/auto/**",
    "research/screen/auto_archive_*/**",
    "research/discovery/**",
    "research/validation/**",
    "research/audit/**",
    "research/memory/**",
    "research/engine/**",
    "research/screen/engine/**",
    # Direct barrier research (V2.0.24): its measurements and its filed screen reports
    "research/barriers/**",
    "research/screen/barriers/**",
    # Trained models on their way into the count (V2.0.18): what a training run wrote, and what waits to be taken in
    "research/ml_engine/**",
    "research/ml_inbox/**",
    "notebooks/**",
)

# The only place an autonomous component may create or change a file directly.
SANDBOX = "research/sandbox"


class ProtectedPath(PermissionError):
    """An autonomous component tried to write outside its sandbox."""


def _relative(path, root: Path | None = None) -> str | None:
    """`path` relative to the repository root with forward slashes, or None when it lies outside it."""
    root = (root or REPO_ROOT).resolve()
    target = Path(path)
    target = target if target.is_absolute() else root / target
    try:
        return PurePosixPath(target.resolve().relative_to(root).as_posix()).as_posix()
    except ValueError:
        return None


def _matches(relative: str, pattern: str) -> bool:
    # Windows does not tell `Atlas_Core` from `atlas_core`, so neither does this.
    relative, pattern = relative.casefold(), pattern.casefold()
    if pattern.endswith("/**"):
        prefix = pattern[:-3]
        if "*" in prefix:
            head = relative.split("/")
            parts = prefix.split("/")
            return len(head) > len(parts) and all(fnmatchcase(a, b) for a, b in zip(head, parts))
        return relative == prefix or relative.startswith(prefix + "/")
    return fnmatchcase(relative, pattern)


def is_protected(path, root: Path | None = None) -> bool:
    """True when `path` is protected infrastructure. A path outside the repository counts as protected."""
    relative = _relative(path, root)
    if relative is None:
        return True
    return any(_matches(relative, pattern) for pattern in PROTECTED)


def assert_research_writable(path, root: Path | None = None) -> Path:
    """The resolved path, if an autonomous component may write to it. Raises ProtectedPath otherwise.

    Only the sandbox is writable. The path is resolved first, so `..` and
    links cannot lead out of it.
    """
    relative = _relative(path, root)
    if relative is None or not (relative.casefold() == SANDBOX or relative.casefold().startswith(SANDBOX + "/")):
        raise ProtectedPath(f"{path} is outside {SANDBOX}/; an autonomous component writes only there")
    if is_protected(path, root):
        raise ProtectedPath(f"{path} is protected infrastructure")
    return (root or REPO_ROOT).resolve() / relative
