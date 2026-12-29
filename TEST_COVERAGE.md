# Test Coverage Report

Last updated: 2026-12-29

## Coverage Summary

Overall coverage: 95%

## Detailed Coverage

```
============================= test session starts ==============================
platform linux -- Python 3.14.4, pytest-9.2.0, pluggy-1.7.0
rootdir: /home/runner/work/ns-sdn/ns-sdn
configfile: pyproject.toml
testpaths: src/ns_sdn, tests
plugins: anyio-4.16.0, hypothesis-6.179.0, cov-7.1.0, platformdirs-4.16.0
collected 82 items

src/ns_sdn/__init__.py .                                                 [  1%]
src/ns_sdn/__about__.py .                                                [  2%]
src/ns_sdn/engine/__init__.py .                                          [  3%]
src/ns_sdn/engine/_core/__init__.py .                                    [  4%]
src/ns_sdn/engine/_core/_containers.py ....                              [  9%]
src/ns_sdn/engine/_core/_defaults.py .                                   [ 10%]
src/ns_sdn/engine/_core/_types.py .                                      [ 12%]
src/ns_sdn/engine/_core/_validators.py .........                         [ 23%]
src/ns_sdn/engine/_internals/__init__.py .                               [ 24%]
src/ns_sdn/engine/_internals/_fits.py .                                  [ 25%]
src/ns_sdn/engine/_internals/_initializers.py ...                        [ 29%]
src/ns_sdn/engine/_internals/_mixins.py ..                               [ 31%]
src/ns_sdn/engine/_internals/_models.py ..                               [ 34%]
src/ns_sdn/engine/_internals/_modules.py ...                             [ 37%]
src/ns_sdn/engine/_internals/_objectives.py .                            [ 39%]
src/ns_sdn/engine/_internals/_predictors.py ..                           [ 41%]
src/ns_sdn/engine/_internals/_trainers.py .                              [ 42%]
src/ns_sdn/exceptions.py .....                                           [ 48%]
src/ns_sdn/spectral_decomposition.py .............                       [ 64%]
src/ns_sdn/spectral_state.py .....                                       [ 70%]
src/ns_sdn/summary.py ..                                                 [ 73%]
src/ns_sdn/typing.py .                                                   [ 74%]
tests/test_spectral_decomposition.py .....................               [100%]

================================ tests coverage ================================
_______________ coverage: platform linux, python 3.14.4-final-0 ________________

Name                                            Stmts   Miss  Cover   Missing
-----------------------------------------------------------------------------
src/ns_sdn/__about__.py                             9      0   100%
src/ns_sdn/__init__.py                              3      0   100%
src/ns_sdn/engine/__init__.py                       3      0   100%
src/ns_sdn/engine/_core/__init__.py                 3      0   100%
src/ns_sdn/engine/_core/_containers.py            141     19    87%   287, 350, 352, 555, 598-633, 674
src/ns_sdn/engine/_core/_defaults.py               31      0   100%
src/ns_sdn/engine/_core/_types.py                  13      0   100%
src/ns_sdn/engine/_core/_validators.py             76      4    95%   152, 156, 244, 315
src/ns_sdn/engine/_internals/__init__.py            3      0   100%
src/ns_sdn/engine/_internals/_fits.py              18      0   100%
src/ns_sdn/engine/_internals/_initializers.py      49      5    90%   125, 186, 191, 200, 208
src/ns_sdn/engine/_internals/_mixins.py            64      8    88%   112, 136-137, 171, 199, 214, 219, 259
src/ns_sdn/engine/_internals/_models.py           163      8    95%   250, 253, 256, 259, 325, 340, 345, 454
src/ns_sdn/engine/_internals/_modules.py          102      1    99%   255
src/ns_sdn/engine/_internals/_objectives.py        40      0   100%
src/ns_sdn/engine/_internals/_predictors.py        96      1    99%   195
src/ns_sdn/engine/_internals/_trainers.py          33      1    97%   149
src/ns_sdn/exceptions.py                            5      0   100%
src/ns_sdn/spectral_decomposition.py              141      3    98%   462, 786, 879
src/ns_sdn/spectral_state.py                       92      7    92%   445-453
src/ns_sdn/summary.py                               8      0   100%
src/ns_sdn/typing.py                                3      0   100%
-----------------------------------------------------------------------------
TOTAL                                            1096     57    95%
Coverage HTML written to dir htmlcov
Coverage XML written to file coverage.xml
============================= 82 passed in 43.39s ==============================
```

## Running Test Coverage Locally

The doctests and the behavioral suite run together with coverage:

```bash
uv sync --group test
uv run pytest
```

Then open `htmlcov/index.html` in your browser for the line-level report.

## Coverage Goals

- Maintain at least 80% overall coverage
- All public APIs should have 100% coverage
- Focus on testing edge cases and error conditions
