"""Sample, Dataset, Score and the EvalLog (one per task x solver run).

    run(dataset, solver, scorer, out, solver_id)   solver(sample) -> answer; scorer(sample, answer) -> Score
    rescore(out, dataset, scorer)                  new scores from the stored answers; the solver is never called

Files: out/outputs.jsonl.gz (one record per sample: id, answer, scores (probs), extra, error, score) and
out/outputs.manifest.json (task, solver, dataset name + sha256 + n, spec, created, n_answered, run, determinism). A log
of another dataset (sha256) is refused. Bytes are deterministic for the same inputs (gzip mtime 0, sorted keys).

Deterministic by default: every run records RunInfo (model hash, engine + version, seed, quant) in
manifest["run"], and reruns a fixed sample (RECHECK samples, picked by id hash) after the run; any score that differs
fails it (NondeterministicError, the log is still written with determinism.ok = false). recheck=0 turns the check off
and the manifest says so ("off": true). recheck_logs is the same comparison for runs made elsewhere (the GPU eval job's
repeat part)."""
import gzip, hashlib, io, json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

LOG, MANIFEST = "outputs.jsonl.gz", "outputs.manifest.json"


RECHECK = 16   # samples asked twice per run (the fixed determinism sample)


class EvalLogError(ValueError):
    pass


class NondeterministicError(EvalLogError):
    """The same sample asked twice gave another score."""


@dataclass(frozen=True)
class RunInfo:
    """What made the answers: the weights (sha256 of the model files, "none" for rules), the engine and its version, the
    seed and the quantization ("fp8", "none", "native" = the checkpoint's own mixed format)."""
    model_sha256: str = "none"
    engine: str = "python"
    engine_version: str = ""
    seed: int = 0
    quant: str = "none"


def recheck_ids(ids, n=RECHECK):
    """The fixed determinism sample: the n ids with the smallest sha256 (same ids for any order of the dataset)."""
    return sorted(ids, key=lambda i: hashlib.sha256(str(i).encode()).hexdigest())[:n]


def recheck_logs(first, again):
    """{id: score value} of the run and of the rerun -> {ok, n, ids, diffs}; a rerun id missing from the run is a diff."""
    ids = sorted(again)
    diffs = [{"id": i, "first": first[i] if i in first else None, "again": again[i]} for i in ids
             if i not in first or first[i] != again[i]]
    return {"ok": not diffs, "n": len(ids), "ids": ids, "diffs": diffs}


@dataclass(frozen=True)
class Sample:
    id: str
    input: Any
    target: Any = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Score:
    value: Any
    answer: Any = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Answer:
    """What a solver may return instead of a bare answer: the answer plus its probabilities and per-variant answers."""
    answer: Any
    scores: Any = None
    extra: Any = None


class Dataset:
    def __init__(self, name, samples):
        self.name, self.samples = name, list(samples)
        ids = [s.id for s in self.samples]
        if len(ids) != len(set(ids)):
            raise EvalLogError(f"dataset {name}: repeated sample ids")
        self.by_id = {s.id: s for s in self.samples}

    def __iter__(self):
        return iter(self.samples)

    def __len__(self):
        return len(self.samples)

    def sha256(self):
        h = hashlib.sha256()
        for s in self.samples:
            h.update(json.dumps([s.id, s.input, s.target], sort_keys=True, default=str).encode() + b"\n")
        return h.hexdigest()


def _dump(x):
    return json.dumps(x, sort_keys=True, default=str, allow_nan=False)


class EvalLog:
    def __init__(self, manifest, records):
        self.manifest, self.records = manifest, records

    def write(self, out):
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:
            for r in self.records:
                g.write((_dump(r) + "\n").encode())
        (out / LOG).write_bytes(buf.getvalue())
        (out / MANIFEST).write_text(json.dumps(self.manifest, indent=1, sort_keys=True) + "\n")
        return self

    @classmethod
    def read(cls, out):
        out = Path(out)
        if not (out / MANIFEST).exists():
            raise EvalLogError(f"{out}: no {MANIFEST}")
        with gzip.open(out / LOG, "rt") as f:
            recs = [json.loads(l) for l in f]
        return cls(json.loads((out / MANIFEST).read_text()), recs)

    def has(self):
        """What the log carries, for Metric.needs: answer, probs (scores), variants (extra)."""
        h = set()
        for r in self.records:
            if r.get("answer") is not None: h.add("answer")
            if r.get("scores") is not None: h.add("probs")
            if r.get("extra") is not None: h.add("variants")
        return h


def _score(scorer, sample, answer):
    if answer is None:
        return None
    s = scorer(sample, answer)
    return asdict(s) if isinstance(s, Score) else {"value": s, "answer": None, "metadata": {}}


def _ask(solver, scorer, s):
    try:
        a = solver(s); err = None
    except Exception as e:                      # one bad sample is a named null, the run goes on
        a, err = None, f"{type(e).__name__}: {e}"
    a = a if isinstance(a, Answer) else Answer(a)
    return {"id": s.id, "answer": a.answer, "scores": a.scores, "extra": a.extra, "error": err,
            "score": _score(scorer, s, a.answer)}


def _value(r):
    return None if r["score"] is None else r["score"]["value"]


def run(dataset, solver: Callable, scorer: Callable, out, solver_id, task=None, spec=None, created=None,
        info: Optional[RunInfo] = None, recheck: int = RECHECK):
    """out None: the log is not written (in-memory runs). recheck: samples asked again (0 = off, recorded)."""
    recs = [_ask(solver, scorer, s) for s in dataset]
    ids = recheck_ids([s.id for s in dataset], recheck) if recheck else []
    again = {i: _value(_ask(solver, scorer, dataset.by_id[i])) for i in ids}
    det = recheck_logs({r["id"]: _value(r) for r in recs if r["id"] in again}, again) if recheck else \
        {"ok": None, "n": 0, "ids": [], "diffs": [], "off": True}
    man = {"task": task or dataset.name, "solver": solver_id, "spec": spec or {},
           "dataset": {"name": dataset.name, "sha256": dataset.sha256(), "n": len(dataset)},
           "created": created or "", "n_answered": sum(r["answer"] is not None for r in recs),
           "run": asdict(info or RunInfo()), "determinism": det}
    log = EvalLog(man, recs)
    if out is not None:
        log.write(out)
    if det["ok"] is False:
        raise NondeterministicError(f"{solver_id} on {dataset.name}: {len(det['diffs'])} of {det['n']} rechecked samples "
                                    f"got another score (e.g. {det['diffs'][0]})")
    return log


def rescore(out, dataset, scorer: Callable, write: Optional[bool] = True):
    log = EvalLog.read(out)
    if log.manifest["dataset"]["sha256"] != dataset.sha256():
        raise EvalLogError(f"{out}: log is of dataset {log.manifest['dataset']['name']} "
                           f"{log.manifest['dataset']['sha256'][:12]}, not {dataset.name} {dataset.sha256()[:12]}")
    for r in log.records:
        r["score"] = _score(scorer, dataset.by_id[r["id"]], r["answer"])
    return log.write(out) if write else log
