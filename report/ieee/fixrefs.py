"""Repair sentences that pointed at subsections dropped by trim.py."""
R = {
    "body/02_methods.tex": [(" (Section~\\ref{s:8.8})", ""), (" (Section~\\ref{s:9.8})", ""),
                            (" after a search picked wrong videos (Section~\\ref{s:7.8})", " after a search picked wrong videos")],
    "body/02_methods.tex#2": [("\\subsection{Data}\\label{s:4.12}\n",
                               "\\subsection{Data}\\label{s:4.12}\nTable~\\ref{t:4.1} lists every data set we used and the studies that used it.\n"),
                              ("\\subsection{Measures}\\label{s:5.6}\n",
                               "\\subsection{Measures}\\label{s:5.6}\nTable~\\ref{t:5.1} defines each measure and the studies that report it.\n")],
    "body/06_p3.tex": [(" (Section~\\ref{s:9.8})", "")],
    "body/08_p6.tex": [("Section~\\ref{s:11.8} explains why that idea did not survive testing.",
                        "We tested this with simulated clone errors. A clone is never sample-aligned with the original, so only "
                        "phase-free features can be compared, and even with a perfect envelope the estimate did not beat the blind "
                        "one (4.03 to 4.06 dB against 4.03 dB LSD), so we did not build the cloning stage.")],
}
for key, pairs in R.items():
    f = key.split("#")[0]
    s = open(f, encoding="utf-8").read()
    for a, b in pairs:
        if a not in s:
            raise SystemExit(f"missing in {f}: {a}")
        s = s.replace(a, b)
    open(f, "w", encoding="utf-8").write(s)
