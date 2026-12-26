"""Prediction cache key: a prediction is known by what produced it, never by its path (a stale file was reused when
predictions were known by path and job name).

key = sha256 of {items, render, weights, decode}:
  items   sha256 of the rows WITHOUT labels: a relabel never invalidates predictions; labels join at score time.
  render  sha256 of the prompt code + a prompt version string.
  weights sha256 manifest of the model folder's weight + config files (cached per folder in a json file keyed by name +
          size + mtime, so a big folder is read once per host).
  decode  everything else that changes the numbers (the user repo builds this dict).
The user repo picks the label keys, the prompt version and the cache file name."""
import hashlib, json, os
from pathlib import Path

WEIGHT_FILES = (".safetensors", ".bin", ".json", ".model", ".txt")


def digest(obj):
    """sha256 of obj as canonical json (sorted keys, no spaces)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def strip_labels(row, label_keys):
    """The row without label_keys, also inside its "parts"."""
    r = {k: v for k, v in row.items() if k not in label_keys}
    if "parts" in r:
        r["parts"] = [{k: v for k, v in p.items() if k not in label_keys} for p in r["parts"]]
    return r


def items_hash(rows, label_keys):
    h = hashlib.sha256()
    for r in rows:
        h.update(digest(strip_labels(r, label_keys)).encode())
    return h.hexdigest()


def render_hash(body, version):
    """body: the prompt code bytes (b"" when none)."""
    return hashlib.sha256(body + version.encode()).hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def weights_hash(model_dir, cache_name):
    """Manifest sha256 of the weight/config files (content, not names). Not a folder: the name is the identity."""
    d = Path(model_dir) if model_dir else None
    if d is None or not d.is_dir():
        return digest({"spec": str(model_dir)})
    cache_p = d / cache_name
    try:
        cache = json.loads(cache_p.read_text())
    except (OSError, ValueError):
        cache = {}
    files, dirty = {}, False
    for f in sorted(x for x in d.rglob("*") if x.is_file() and x.name != cache_name and x.suffix in WEIGHT_FILES):
        st = f.stat()
        rel, stamp = str(f.relative_to(d)), f"{st.st_size}:{int(st.st_mtime)}"
        c = cache.get(rel)
        if not c or c["stamp"] != stamp:
            c, dirty = {"stamp": stamp, "sha": file_sha(f)}, True
            cache[rel] = c
        files[rel] = c["sha"]
    if dirty:
        try:
            tmp = cache_p.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache))
            os.replace(tmp, cache_p)
        except OSError as e:   # read-only weights: hash again next time, never fail the eval
            print(f"cachekey: weights hash cache not written in {d}: {e}", flush=True)
    return hashlib.sha256("".join(f"{n} {files[n]}\n" for n in sorted(files)).encode()).hexdigest()


def key(items, render, weights, dec):
    return digest({"items": items, "render": render, "weights": weights, "decode": dec})


def launch_key(items, model_spec, dec, render=""):
    """At launch (the runner may not hold the weights): what it knows."""
    return digest({"items": items, "model": model_spec, "decode": dec, "render": render})


def stamp(path, k):
    """Write "ck" = k into every json line of path."""
    p = Path(path)
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    p.write_text("".join(json.dumps({**r, "ck": k}) + "\n" for r in rows))


def check_same(rows_by_file):
    """{file: [rows]} -> the one key they share; ValueError when batches came from different keys (stale reuse)."""
    keys = {}
    for f, rows in rows_by_file.items():
        for r in rows:
            keys.setdefault(r.get("ck"), f)
    if len(keys) > 1:
        raise ValueError("batches from different cache keys (stale or mixed predictions): "
                         + ", ".join(f"{(k or 'none')[:12]} in {Path(f).name}" for k, f in keys.items()))
    return next(iter(keys), None)
