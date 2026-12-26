"""Cache key: labels never change the key; items, prompt, weights and decode each do; mixed batches are refused. Fake
weights, no GPU."""
import json
import os

import pytest

from mleval.predict import cachekey as CK

LABELS = ("target_probs", "move_bp")
ROWS = [{"id": f"n{i}", "prompt": f"news {i}", "options": ["L", "S", "W"],
         "parts": [{"hold": "2h", "target_probs": [0.2, 0.3, 0.5], "move_bp": 12.0}]} for i in range(20)]


def test_labels_do_not_change_the_key_but_items_do():
    relabelled = json.loads(json.dumps(ROWS))
    relabelled[0]["parts"][0]["target_probs"] = [1, 0, 0]
    relabelled[0]["parts"][0]["move_bp"] = -99
    assert CK.items_hash(ROWS, LABELS) == CK.items_hash(relabelled, LABELS)
    changed = json.loads(json.dumps(ROWS)); changed[7]["prompt"] = "edited"
    assert CK.items_hash(ROWS, LABELS) != CK.items_hash(changed, LABELS)
    assert CK.strip_labels({"id": 1, "move_bp": 3}, LABELS) == {"id": 1}


def test_the_key_shape_is_pinned():
    """Stored keys depend on these bytes: a change here invalidates every cached prediction."""
    assert CK.digest({"b": 1, "a": [1, 2]}) == __import__("hashlib").sha256(b'{"a":[1,2],"b":1}').hexdigest()
    assert CK.key("i", "r", "w", {"k": 1}) == CK.digest({"items": "i", "render": "r", "weights": "w", "decode": {"k": 1}})
    assert CK.launch_key("i", "m", ["x"]) == CK.digest({"items": "i", "model": "m", "decode": ["x"], "render": ""})
    assert CK.render_hash(b"", "v1") == __import__("hashlib").sha256(b"v1").hexdigest()


def test_every_part_changes_the_key(tmp_path):
    w = tmp_path / "w"; w.mkdir()
    (w / "model.safetensors").write_bytes(b"step 2263"); (w / "config.json").write_text("{}"); (w / "skip.py").write_text("")
    k = lambda: CK.key(CK.items_hash(ROWS, LABELS), CK.render_hash(b"P = 1", "v"), CK.weights_hash(w, ".w.json"), {"q": "fp8"})
    base = k()
    assert base == k() and json.loads((w / ".w.json").read_text()).keys() == {"config.json", "model.safetensors"}
    (w / "model.safetensors").write_bytes(b"step 1811")      # same path, other weights
    os.utime(w / "model.safetensors", ns=(1, 1))
    assert k() != base
    assert CK.render_hash(b"P = 1", "v") != CK.render_hash(b"P = 2", "v") != CK.render_hash(b"P = 2", "v2")
    assert CK.weights_hash("hf:base", ".w.json") == CK.digest({"spec": "hf:base"}) and CK.weights_hash(None, ".w.json")


def test_a_bad_cache_file_is_rehashed_and_a_read_only_folder_still_hashes(tmp_path, monkeypatch, capsys):
    w = tmp_path / "w"; w.mkdir(); (w / "a.bin").write_bytes(b"x"); (w / ".w.json").write_text("not json")
    h = CK.weights_hash(w, ".w.json")
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("read-only")))
    (w / "a.bin").write_bytes(b"yy")
    assert CK.weights_hash(w, ".w.json") != h and "not written" in capsys.readouterr().out


def test_stamp_and_check_same(tmp_path):
    f, g = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    f.write_text('{"id": 1}\n\n{"id": 2}\n'); CK.stamp(f, "K1")
    rows = [json.loads(l) for l in f.read_text().splitlines()]
    assert rows == [{"id": 1, "ck": "K1"}, {"id": 2, "ck": "K1"}]
    assert CK.check_same({f: rows}) == "K1" and CK.check_same({}) is None
    with pytest.raises(ValueError, match="different cache keys"):
        CK.check_same({f: rows, g: [{"id": 3}]})
