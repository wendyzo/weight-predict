"""Optional normalization utility.

predict.py's `run()` returns real kilogram values and does not call this
module. If a caller wants relative/normalized values instead (e.g. to
avoid persisting absolute weight), it can apply `normalize()` itself on
top of predict.py's output. Both the `main` (statistical) branch and the
future `ml` branch expose the same function here, so anyone who does
choose to normalize gets an identical formula regardless of branch.
"""


def normalize(value: float, baseline: float) -> float:
    """Return the relative change of `value` from `baseline`.

    result = (value - baseline) / baseline
    """
    if baseline == 0:
        raise ValueError("baseline must be non-zero")
    return (value - baseline) / baseline
