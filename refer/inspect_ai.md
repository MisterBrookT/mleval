# Inspect AI (UK AISI) — https://github.com/UKGovernmentBEIS/inspect_ai, MIT

What: Task = Dataset + Solver + Scorer; Sample, Score, Metric, EvalLog. What we take: the words and the split (solver
makes answers, scorer judges stored answers, so rescore never calls the solver). Not taken: the async runner, model
providers (the user repo's job), the log viewer.
