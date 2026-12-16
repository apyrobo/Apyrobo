"""Run the golden task suite with the rest of the tests.

``golden_tasks.py`` does not match pytest's ``test_*.py``, so a plain ``pytest``
never collected it and a broken golden task went unseen.
"""

from tests.golden.golden_tasks import *  # noqa: F403
