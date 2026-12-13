# Contributing to `sci-agent-guard`

Contributions that improve deterministic verification, add scholarly API adapters, or expand offline test coverage are welcome.

## Development Setup

```bash
git clone https://github.com/ibenhanan5757-beep/sci-agent-guard.git
cd sci-agent-guard
pip install -e .
python -m unittest discover -s tests -v
```

## Guidelines

1. **Zero mandatory third-party runtime dependencies:** Core verification modules must rely strictly on the Python 3.10+ standard library so audits run reliably in restricted or offline environments.
2. **Offline deterministic tests:** Networked scholarly API helpers must have mocked unit tests in `tests/` so CI passes without live network assumptions.
3. **Pull requests:** Open an issue first for architectural changes, include unit tests covering new behavior, and ensure `python -m unittest discover -s tests -v` passes across Linux and Windows.
