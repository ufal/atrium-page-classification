"""
tests/conftest.py – session-level setup shared by all test modules.

Inserts the project root onto sys.path so bare `import utils` etc. work regardless of the
working directory pytest is invoked from. (The research scripts and their sys.path entry are on
the `research` branch.)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
