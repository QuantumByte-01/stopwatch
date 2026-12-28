# Contributing to STOPWATCH

Thank you for helping improve risk-controlled supervision for autonomous AI agents.

## Development Setup

```bash
git clone https://github.com/QuantumByte-01/stopwatch.git
cd stopwatch
pip install -e ".[dev,neural]"
pytest -q tests
```

## Engineering & Scientific Standards

1. **Zero Data or Label Leakage:** Sealed benchmark grades (`c_t`, `passed`, `resolved`, `official_grade`) must never enter `StatusVector`, feature extraction, or live policies.
2. **Causal Integrity:** Never derive `max_steps` from future trajectory length `len(steps)`.
3. **Default to Shadow Mode:** Any new control action (`VERIFY`, `HALT`, `REDIRECT`, `RESTART`) must stay passive in Stage A shadow mode until certified.
4. **Honest Reporting:** Separate net accuracy delta (`rescues - harms`) from paired harm rate (`1 -> 0`) and report unknown grades as `"unknown"`.
5. **Tests Required:** Add targeted unit/regression tests under `tests/` and verify `pytest -q tests` passes before opening a PR.

## Good First Issues

- Add an OpenTelemetry span-to-`AgentStep` importer under `stopwatch_control/importers/`.
- Add a GitHub Actions cost-regression formatter for `stopwatch analyze`.
- Add integration examples for additional agent frameworks (AutoGen, CrewAI, PydanticAI).
