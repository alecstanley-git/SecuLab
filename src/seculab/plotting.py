import subprocess
from pathlib import Path

from matplotlib.figure import Figure

SRC = Path(__file__).parents[1]


def _git(*args: str) -> str:
    """Output of a git command run in src/, blank if it fails (e.g. not a repository)"""
    return subprocess.run(
        ["git", *args], cwd=SRC, capture_output=True, text=True, check=False
    ).stdout.strip()


def code_version() -> str:
    """
    Current commit, marked -dirty if anything in src/ is uncommitted.
    Changes elsewhere, such as regenerated figures, don't affect the results so are ignored
    """
    commit = _git("rev-parse", "--short", "HEAD")
    return f"{commit}-dirty" if _git("status", "--porcelain", ".") else commit


def save_figure(fig: Figure, run: str, name: str, settings: str = "") -> None:
    """
    Save to figures/<run>/<name>.pdf, with the git commit and settings in the PDF metadata
    """
    path = Path("figures") / run / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        bbox_inches="tight",
        metadata={
            "Title": f"{run}: {name}",
            "Subject": settings,
            "Keywords": code_version(),
        },
    )
