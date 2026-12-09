"""Fetch source/assets at explicit revisions; never modify upstream worktrees."""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "microduck_rl": ("https://github.com/pollen-robotics/microduck_rl.git", "5cb94acc14fdaeca0e0e2b20e076b18761db0aaf"),
    "microduck": ("https://github.com/pollen-robotics/microduck.git", "446663130b50546f39ee62727afca09386724c36"),
}


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def pinned(name, path=None, fetch=False):
    url, revision = PINS[name]
    path = Path(path or ROOT / ".upstream" / name).resolve()
    if fetch and not path.exists():
        path.mkdir(parents=True)
        git(path, "init")
        git(path, "remote", "add", "origin", url)
    if fetch and (path / ".git").exists() and not (path / ("pyproject.toml" if name == "microduck_rl" else "Cargo.toml")).exists():
        git(path, "fetch", "--depth=1", "origin", revision)
        git(path, "checkout", "--detach", revision)
    if not (path / ".git").exists() or git(path, "rev-parse", "HEAD") != revision:
        raise RuntimeError(f"expected {name} at {revision}: {path}; run python -m tiny_sonic.upstream")
    if git(path, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"tracked upstream files are modified: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", metavar="UPSTREAM")
    for name in parser.parse_args().names or PINS:
        if name not in PINS:
            parser.error(f"unknown upstream {name!r}; choose {', '.join(PINS)}")
        print(pinned(name, fetch=True))


if __name__ == "__main__":
    main()