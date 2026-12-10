import re, os, glob
R = [("Terminology (CSTT) maintains", "Terminology (CSTT)~\cite{cstt} maintains"),
     ("AI4Bharat's Indic Parler-TTS is a larger model", "AI4Bharat's Indic Parler-TTS~\cite{indic2024} is a larger model"),
     ("Mandarin lectures by Tseng and colleagues", "Mandarin lectures by Tseng and colleagues~\cite{tseng}"),
     ("Mandarin lecture corpora by Tseng and colleagues", "Mandarin lecture corpora by Tseng and colleagues~\cite{tseng}"),
     ("(Gamper, 2018 and others)", "\cite{gamper2018}"),
     ("adjusted with Holm's method", "adjusted with Holm's method~\cite{holm1979}"),
     ("we used Gries' deviation of proportions", "we used Gries' deviation of proportions~\cite{gries2008}"),
     ("(ITU-R BT.1359,", "(ITU-R BT.1359~\cite{itu-r1998},"),
     ("Read speech came from FLEURS in the same languages.", "Read speech came from FLEURS~\cite{conneau2023} in the same languages."),
     ("NLLB Team (2022)", "NLLB Team~\cite{nllb2022}")]
for f in glob.glob("body/*.tex"):
    s = open(f, encoding="utf-8").read()
    for a, b in R:
        s = s.replace(a, b)
    open(f, "w", encoding="utf-8").write(s)
EQ = {"logit": r"\begin{equation}\mathrm{logit}\,P(\mathrm{keep}) = \beta_0 + u_{\mathrm{term}} + u_{\mathrm{lang}} + u_{\mathrm{course}} + u_{\mathrm{term}\times\mathrm{lang}} + u_{\mathrm{course}\times\mathrm{lang}}\label{eq:p2}\end{equation}",
      "minimise": r"\begin{equation}\min\ \sum_j (1+\lambda m_j)\,h_j + \mu \sum_i (d_i - l_i) + \epsilon \sum_i |o_i - W(s_i)|\label{eq:p1}\end{equation}"}
for f in glob.glob("body/*.tex"):
    s = open(f, encoding="utf-8").read()
    s = s.replace("Lundeby's noise-floor truncation)", "Lundeby's noise-floor truncation~\cite{lundeby1995})")
    s = re.sub(r"^%EQ (logit|minimise).*$", lambda m: EQ[m.group(1)], s, flags=re.M)
    if f.endswith("10_end.tex"):
        i = s.index("\section{Declared hypotheses")
        open("body/11_app.tex", "w", encoding="utf-8").write(s[i:])
        s = s[:i]
    open(f, "w", encoding="utf-8").write(s)
