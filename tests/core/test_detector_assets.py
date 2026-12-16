"""An evaluator can reproduce the exact model even when the path is overridden."""
from hashlib import sha256
import runpy

import pytest

from reham.perception.assets import BPE, detector_input
from reham.runtime.config import ROOT


def detector_files(tmp_path):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"weights")
    package = tmp_path / "detector"
    (package / BPE).parent.mkdir(parents=True)
    (package / BPE).write_bytes(b"vocabulary")
    (package / "__init__.py").write_text("pass")
    return checkpoint, package


def test_detector_audits_same_open_bytes_without_leaking_paths(tmp_path):
    checkpoint, package = detector_files(tmp_path)
    with detector_input(checkpoint, package) as (source, assets):
        assert source.tell() == 0 and source.read() == b"weights"
        assert assets["checkpoint_sha256"] == sha256(b"weights").hexdigest()
        assert assets["tokenizer_sha256"] == sha256(b"vocabulary").hexdigest()
        assert assets["checkpoint_bytes"] == 7 and assets["confidence_threshold"] == .2
        assert str(tmp_path) not in str(assets)
    with pytest.raises(ValueError, match="changed"):
        with detector_input(checkpoint, package):
            checkpoint.write_bytes(b"new data")


@pytest.mark.parametrize("change", ["checkpoint", "bpe", "source", "threshold"])
def test_audit_rejects_different_assets_even_if_summary_and_event_agree(tmp_path, monkeypatch, change):
    checkpoint, package = detector_files(tmp_path)
    with detector_input(checkpoint, package) as (_, reference):
        pass
    if change == "checkpoint":
        checkpoint.write_bytes(b"another")
    elif change == "bpe":
        (package / BPE).write_bytes(b"VOCABULARY")
    elif change == "source":
        (package / "__init__.py").write_text("x = 2")
    with detector_input(checkpoint, package, .3 if change == "threshold" else .2) as (_, different):
        pass
    check = runpy.run_path(str(ROOT / "scripts/validate_one_system.py"))["check_detector"]
    monkeypatch.setitem(check.__globals__, "_detector_reference", lambda: reference)
    end = dict(detector_assets=reference)
    assert check(dict(calls=1, assets=reference), end) == reference
    with pytest.raises(ValueError, match="mismatch"):
        check(dict(calls=1, assets=different), dict(detector_assets=different))
    with pytest.raises(ValueError, match="changed"):
        check(dict(calls=0, assets=None), end)
    with pytest.raises(ValueError, match="unrecorded"):
        check(dict(calls=1, assets=None), dict(detector_assets=None))
    assert check(dict(calls=0, assets=None), dict(detector_assets=None)) is None
