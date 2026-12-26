"""Pinned inputs: fetch a file by sha256 into a local cache, fail loudly if missing or changed; never return an
unchecked file. The pins file is json {"files": {name: {sha256, ...where to download}}}; the user repo passes the
download function (pin -> local path) and the cache folder."""
import hashlib, json, shutil
from pathlib import Path


class PinError(RuntimeError):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(pins):
    return json.loads(Path(pins).read_text())["files"]


def _where(pin):
    return f"{pin['repo']}@{pin['revision']}:{pin['path']}" if {"repo", "revision", "path"} <= set(pin) else "its source"


def fetch(name, pins, cache, download, local=None, hint=""):
    """-> path of the pinned file `name`, sha256 checked. Order: `local` (if its hash matches), cache/<sha256>, download.
    PinError when it is not pinned, cannot be fetched, or the hash differs. hint: appended to a fetch failure."""
    P = load(pins)
    if name not in P:
        raise PinError(f"{name}: not pinned in {pins}")
    pin = P[name]
    want = pin["sha256"]
    if local and Path(local).exists():
        got = sha256(local)
        if got != want:
            raise PinError(f"{local}: sha256 {got} != pinned {want} ({pins}); the check would compare other inputs")
        return Path(local)
    c = Path(cache) / want
    if c.exists() and sha256(c) == want:
        return c
    try:
        src = download(pin)
    except Exception as e:                            # network / auth / missing revision: say which pin, then stop
        raise PinError(f"{name}: cannot fetch {_where(pin)} ({type(e).__name__}: {e}){hint}") from e
    got = sha256(src)
    if got != want:
        raise PinError(f"{name}: fetched sha256 {got} != pinned {want} ({_where(pin)})")
    c.parent.mkdir(parents=True, exist_ok=True)
    tmp = c.with_suffix(".tmp")
    shutil.copyfile(src, tmp); tmp.replace(c)
    return c


def materialize(base, pins, cache, download, hint=""):
    """Put every pinned file at base/<name>: a file already there must match its sha256 (else PinError); a missing one
    is fetched into the cache and symlinked in. -> n files."""
    base = Path(base)
    for name in load(pins):
        t = base / name
        if t.exists():
            fetch(name, pins, cache, download, local=t, hint=hint)
            continue
        c = fetch(name, pins, cache, download, hint=hint)
        if t.is_symlink():                                # a dangling link (an evicted synced folder): replace it
            t.unlink()
        t.parent.mkdir(parents=True, exist_ok=True)
        t.symlink_to(c)
    return len(load(pins))


def check(pins, cache, download, hint=""):
    """Every pinned file fetches (cache or download) with its sha256. -> [problem]."""
    bad = []
    for name in load(pins):
        try:
            fetch(name, pins, cache, download, hint=hint)
        except PinError as e:
            bad.append(str(e))
    return bad
