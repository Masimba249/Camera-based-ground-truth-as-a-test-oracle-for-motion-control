## What and why

<!-- What does this change, and what problem does it solve? Link the issue: "Closes #123". -->

## How it was tested

<!-- Commands you ran. If oracle accuracy or gate run counts changed, give before/after numbers. -->

## Checklist

- [ ] `make lint` (or `python -m flake8 motion_oracle tests scripts`) passes
- [ ] `make test` passes
- [ ] New behaviour has tests that run on the simulator
- [ ] Golden build is still accepted and regressions still rejected (if the oracle, metrics, stats or sim changed)
- [ ] Docs in `docs/` updated where behaviour changed
