"""Pins: a pinned file is fetched by sha256 into a cache and fails loudly if missing or changed. A fake pins file and
a fake downloader, no network."""
import hashlib, json

import pytest

from mleval.predict import pins as P


@pytest.fixture
def pinfile(tmp_path):
    src = tmp_path / "items.gz"; src.write_bytes(b"pinned bytes")
    f = tmp_path / "pins.json"
    f.write_text(json.dumps({"files": {"data/x.gz": {"repo": "o/r", "revision": "abc", "path": "x.gz",
                                                       "sha256": hashlib.sha256(b"pinned bytes").hexdigest()}}}))
    return f, src, tmp_path / "cache"


def no_dl(pin):
    raise AssertionError("no download")


def test_fetch_downloads_once_then_uses_the_cache(pinfile):
    f, src, c = pinfile
    calls = []
    dl = lambda pin: calls.append(pin) or src
    p = P.fetch("data/x.gz", f, c, dl)
    assert p.read_bytes() == b"pinned bytes" and len(calls) == 1
    assert P.fetch("data/x.gz", f, c, dl) == p and len(calls) == 1


def test_a_matching_local_file_is_used(pinfile):
    f, src, c = pinfile
    assert P.fetch("data/x.gz", f, c, no_dl, local=src) == src


def test_a_changed_local_file_fails(pinfile, tmp_path):
    f, _, c = pinfile
    bad = tmp_path / "bad.gz"; bad.write_bytes(b"other")
    with pytest.raises(P.PinError, match="!= pinned"):
        P.fetch("data/x.gz", f, c, no_dl, local=bad)


def test_a_fetched_file_with_another_hash_fails_and_is_not_cached(pinfile, tmp_path):
    f, _, c = pinfile
    bad = tmp_path / "bad.gz"; bad.write_bytes(b"other")
    with pytest.raises(P.PinError, match="fetched sha256"):
        P.fetch("data/x.gz", f, c, lambda pin: bad)
    assert not c.exists()


def test_missing_remote_fails_loudly_with_the_hint(pinfile):
    f, _, c = pinfile
    def dl(pin):
        raise FileNotFoundError("404")
    with pytest.raises(P.PinError, match="cannot fetch o/r@abc:x.gz .*404.*; needs access"):
        P.fetch("data/x.gz", f, c, dl, hint="; needs access")
    assert P.check(f, c, dl) and "cannot fetch" in P.check(f, c, dl)[0]


def test_a_pin_without_repo_fields_still_says_what_failed(tmp_path):
    f = tmp_path / "p.json"; f.write_text(json.dumps({"files": {"a": {"sha256": "0" * 64}}}))
    def dl(pin):
        raise OSError("x")
    with pytest.raises(P.PinError, match="cannot fetch its source"):
        P.fetch("a", f, tmp_path / "c", dl)


def test_an_unpinned_name_fails(pinfile):
    f, _, c = pinfile
    with pytest.raises(P.PinError, match="not pinned"):
        P.fetch("data/nope.gz", f, c, no_dl)


def test_materialize_links_missing_files_and_checks_present_ones(pinfile, tmp_path):
    f, src, c = pinfile
    base = tmp_path / "build"
    (base / "data").mkdir(parents=True); (base / "data/x.gz").symlink_to(tmp_path / "evicted")   # dangling
    assert P.materialize(base, f, c, lambda pin: src) == 1
    assert (base / "data/x.gz").read_bytes() == b"pinned bytes"
    assert P.check(f, c, no_dl) == [] and P.materialize(base, f, c, no_dl) == 1   # present and right: kept
    (base / "data/x.gz").unlink(); (base / "data/x.gz").write_bytes(b"edited")
    with pytest.raises(P.PinError, match="!= pinned"):
        P.materialize(base, f, c, lambda pin: src)
