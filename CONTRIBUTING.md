# Contributing

Grown out of the original project's wiki page on working with the repository.
That page was written when patches travelled by email; the workflow below is
the one GitHub established since.

## Getting a working copy

```bash
git clone https://github.com/MarcusGrum/pybrain.git
cd pybrain
pip install -e ".[test]"
python -m pytest
```

37 tests should pass and one should be skipped — the skipped one needs the
RL-Glue codec, which is no longer distributed. Anything else failing is worth
an issue.

To work on the physics environments or the plotting tools, add those extras:

```bash
pip install -e ".[test,plotting,environments]"
```

## Proposing a change

Fork the repository on GitHub, then work on a branch:

```bash
git remote add upstream https://github.com/MarcusGrum/pybrain.git
git checkout -b my-change
# edit, then
python -m pytest
git commit -am "Describe what changes and why"
git push origin my-change
```

Open a pull request from that branch. To pick up what happened here in the
meantime:

```bash
git fetch upstream
git rebase upstream/master
```

## What a change should bring with it

**A test.** Tests live under `pybrain/tests/unittests`, mirroring the package
layout. Most are doctests in the module docstring; look at an existing one for
the shape. Files must be named `test_*.py` to be collected — a leading
underscore marks a test as deliberately disabled.

If a test needs a package that may be absent, declare it:

```python
_dependencies = ['mujoco']
```

The suite then skips it with a reason instead of failing. That convention
predates this fork; `conftest.py` teaches it to pytest.

**The existing naming style.** `mixedCase` for methods and attributes,
`CapWords` for classes. It is not what PEP 8 would say, but consistency inside
a library beats consistency with the outside world.

**Documentation, if the change is visible from outside.** The sources are in
`docs/sphinx`. Examples in those pages are executed, not just displayed:

```bash
cd docs/sphinx
python -m sphinx -b doctest . _doctest
```

All 133 pass at the moment; keep it that way. Where an example prints
something that cannot reproduce — anything from randomly initialised weights —
write `array([...])` rather than a number from one particular run.

Rebuild the HTML and the PDF only when the documentation is the point of the
change; both are committed artefacts and produce large diffs.

## Things worth knowing before you start

- Supported versions and the modules that are no longer available are in
  `docs/sphinx/advanced/status.txt`.
- The library was modernised recently: SciPy 1.12 removed the numpy aliases
  that the original sources imported everywhere, and numpy 2 removed several
  more names. If something looks like it was written for an older stack, it
  probably was.
- Physics environments run on MuJoCo. The `.xode` scene files are unchanged
  and translated on load.
