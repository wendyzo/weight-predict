"""Shared normalization logic.

Both the `main` (statistical) branch and the future `ml` branch import this
module so that every consumer of history.json can rely on a single,
consistent definition of "normalized value" regardless of which branch
produced the output.
"""


def normalize(value: float, baseline: float) -> float:
    """Return the relative change of `value` from `baseline`.

    result = (value - baseline) / baseline

    This is the only normalization primitive the project uses. No branch
    should ever output an absolute weight value; every number that leaves
    predict.py must be passed through this function first.
    """
    if baseline == 0:
        raise ValueError("baseline must be non-zero")
    return (value - baseline) / baseline
