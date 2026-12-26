"""Invariants: whatever the bytes, fetch returns a file whose sha256 is the pinned one, from local, cache or download
alike, and the cache holds it under that sha; any other bytes (local or downloaded) are a PinError, never a returned
path; materialize twice gives the same files."""
# passes-on-base: invariant property, no bug fixed (docs/code_quality.md "Invariants")
import hashlib, json, tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from mleval.predict import pins as P

S = settings(database=None, derandomize=True, deadline=None, max_examples=40)


def setup(d, data):
    src = d / "src"; src.write_bytes(data)
    pins = d / "pins.json"
    pins.write_text(json.dumps({"files": {"a/x": {"sha256": hashlib.sha256(data).hexdigest()}}}))
    return src, pins


@S
@given(st.binary(max_size=64), st.binary(max_size=64))
def test_fetch_returns_only_the_pinned_sha(data, other):
    with tempfile.TemporaryDirectory() as t:
        d = Path(t); src, pins = setup(d, data); want = hashlib.sha256(data).hexdigest()
        got = P.fetch("a/x", pins, d / "c", lambda pin: src)
        assert P.sha256(got) == want and got.name == want
        assert P.fetch("a/x", pins, d / "c", lambda pin: 1 / 0) == got          # cached: no download
        if other != data:
            bad = d / "bad"; bad.write_bytes(other)
            with pytest.raises(P.PinError):
                P.fetch("a/x", pins, d / "c2", lambda pin: bad)
            with pytest.raises(P.PinError):
                P.fetch("a/x", pins, d / "c", lambda pin: src, local=bad)


@S
@given(st.binary(max_size=64))
def test_materialize_is_idempotent(data):
    with tempfile.TemporaryDirectory() as t:
        d = Path(t); src, pins = setup(d, data)
        for _ in range(2):
            assert P.materialize(d / "base", pins, d / "c", lambda pin: src) == 1
            assert (d / "base/a/x").read_bytes() == data
        assert P.check(pins, d / "c", lambda pin: 1 / 0) == []
