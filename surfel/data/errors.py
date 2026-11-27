"""Shared exception types for the data layer.

``DatasetError`` lives here rather than in ``parser.py`` so that modules which
also refuse bad datasets (``align.py``) can raise the same class without
importing the parser -- the parser is the heaviest module in the layer and
everything else imports it, so the arrow must not point back.
"""

from __future__ import annotations


class DatasetError(ValueError):
    """A dataset cannot be used as configured, for a stated reason.

    ``ValueError`` rather than ``RuntimeError`` on purpose: a bad
    dataset/config pairing is the common failure for a new run, and the CLI's
    clean-message path (``main()`` catching ``ValueError``/``KeyError``) should
    cover it instead of printing a traceback. ``GaugeMismatchError`` already
    made the same choice.
    """


__all__ = ["DatasetError"]
