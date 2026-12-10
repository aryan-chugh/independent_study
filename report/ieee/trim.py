"""Shorten the IEEE version: drop subsections that repeat material covered elsewhere in the paper.
The HTML source keeps everything; only the LaTeX body is trimmed."""
import re

DROP = {
    "01_intro": ["How to read this report", "Sentence segmentation and incremental", "Room acoustics", "Text on slides"],
    "02_methods": ["Planning the timing", "Rooms and audio", "Tools we tried and dropped", "Compute",
                   "Reading and rewriting slides", "What the automatic judges cannot tell"],
    "04_p1": ["Problems along the way"],
    "05_p4": ["Problems along the way"],
    "06_p3": ["Problems along the way"],
    "08_p6": ["Problems along the way"],
    "09_p5": ["Problems along the way"],
    "10_end": ["How the findings fit together"],
}


def drop_sub(s, title):
    m = re.search(r"\\subsection\{" + re.escape(title), s)
    if not m:
        raise SystemExit(f"not found: {title}")
    nxt = re.search(r"\\(?:sub)?section\{", s[m.end():])
    end = m.end() + nxt.start() if nxt else len(s)
    return s[:m.start()] + s[end:]


for f, titles in DROP.items():
    p = f"body/{f}.tex"
    s = open(p, encoding="utf-8").read()
    for t in titles:
        s = drop_sub(s, t)
    open(p, "w", encoding="utf-8").write(s)

# appendices: keep only the declared hypotheses table
p = "body/11_app.tex"
s = open(p, encoding="utf-8").read()
s = s[:s.index("\\section{Cluster jobs}")]
open(p, "w", encoding="utf-8").write(s)
