"""Declared dependencies must cover every direct import.

``pyarrow`` was used directly -- ``store.py`` reads and writes every archive
partition through ``read_parquet``/``to_parquet``, ``sync.py`` imports
``pyarrow.parquet`` to probe partitions, and ``scripts/repair_parquet.py``
imports it at top level -- yet it appeared in neither ``pyproject.toml``'s core
dependencies nor ``requirements.txt``.  It worked only because Streamlit
requires it transitively, so a fresh ``pip install -e ".[dev]"`` (the README's
first path) failed on the first Parquet read with ``ImportError``.

These tests pin the declaration so the next direct import cannot silently
rely on a transitive one.

``requirements.txt`` is not a second copy of the dependency list: it forwards
to ``pyproject.toml`` (``-e .[dev,app]``), which is the single source of truth
alongside ``uv.lock``.  A hand-maintained mirror drifts -- it already lacked a
trailing newline and duplicated every floor by hand -- so the tests below pin
the forwarder instead of re-checking a duplicated list.
"""

from __future__ import annotations

import os
import re
import tomllib

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _core_dependencies() -> list[str]:
    with open(os.path.join(_ROOT, "pyproject.toml"), "rb") as fh:
        project = tomllib.load(fh)["project"]
    return list(project.get("dependencies", []))



def _declared(name: str) -> bool:
    return any(
        re.match(rf"{re.escape(name)}(\s*[<>=!~].*)?$", dep.strip(), re.I)
        for dep in _core_dependencies()
    )


class TestPyarrowIsDeclared:
    def test_pyarrow_is_a_core_dependency(self):
        assert _declared("pyarrow"), (
            "pyarrow is imported directly by store.py/sync.py/repair_parquet.py "
            "but is not in pyproject.toml core dependencies; a core-only install "
            "fails on the first Parquet read"
        )

    def test_requirements_forwards_to_pyproject(self):
        # requirements.txt must stay a forwarder (`-e .[dev,app]`), never a
        # hand-copied list: a copied list is a second source of truth that
        # drifts from pyproject.toml (and from uv.lock) silently.
        with open(
            os.path.join(_ROOT, "requirements.txt"), encoding="utf-8"
        ) as fh:
            lines = [
                line.strip()
                for line in fh
                if line.strip() and not line.strip().startswith("#")
            ]
        assert lines == ["-e .[dev,app]"], (
            "requirements.txt must contain only `-e .[dev,app]` (forwarding "
            "to pyproject.toml); declare dependencies in pyproject.toml "
            f"instead, got: {lines!r}"
        )

    def test_requirements_ends_with_newline(self):
        with open(os.path.join(_ROOT, "requirements.txt"), "rb") as fh:
            assert fh.read().endswith(b"\n"), (
                "requirements.txt must end with a trailing newline"
            )
