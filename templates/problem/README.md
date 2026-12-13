# Problem template

`toy_problem` evolves `features(x)` for a least-squares model of a 1-D signal. It is CPU-only and runs in seconds, so it doubles as the harness's end-to-end test problem.

To start a new problem, copy `toy_problem/` into your own project, rename it, and replace the data, evaluator, task text and sandbox worker. The contract is described in `HARNESS.md` at the repository root.
