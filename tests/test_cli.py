from __future__ import annotations

from pathlib import Path

import pytest
import typer

import harness.cli as cli


def test_resolve_bundle_uses_explicit_existing_path(tmp_path: Path):
    bundle = tmp_path / "bundle.tar.gz"
    bundle.write_text("test")
    assert cli._resolve_bundle(bundle) == bundle.resolve()


def test_resolve_bundle_uses_single_artifact_when_unspecified(tmp_path: Path, monkeypatch):
    bundle = tmp_path / "release.tar.gz"
    bundle.write_text("test")
    monkeypatch.setattr(cli, "ARTIFACTS_DIR", tmp_path)
    assert cli._resolve_bundle(None) == bundle.resolve()


def test_resolve_bundle_errors_when_multiple_artifacts_found(tmp_path: Path, monkeypatch):
    (tmp_path / "one.tar.gz").write_text("one")
    (tmp_path / "two.tar.gz").write_text("two")
    monkeypatch.setattr(cli, "ARTIFACTS_DIR", tmp_path)
    with pytest.raises(typer.BadParameter):
        cli._resolve_bundle(None)
