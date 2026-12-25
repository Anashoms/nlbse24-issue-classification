"""Keyword-rule baseline shared by the pilot (baseline.py) and the main experiments (classical.py)."""
import re

import numpy as np


def rule_predict(texts):
    """Keyword heuristic: '?' / how-to -> question; error words -> bug; otherwise feature."""
    out = []
    for t in texts:
        s = t.lower()
        title = s.split("\n", 1)[0]
        if "?" in title or re.match(r"(how|why|what|is there|can i|does)\b", title):
            out.append("question")
        elif re.search(r"\b(error|crash|exception|fail|bug|traceback|segfault|regression)", s):
            out.append("bug")
        else:
            out.append("feature")
    return np.array(out)
