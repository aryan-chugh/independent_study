"""Convert the HTML report parts into IEEEtran LaTeX body files (one per part) in ieee/body/."""
import html, os, re, sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "body")
os.makedirs(OUT, exist_ok=True)
PARTS = ["01_intro", "02_methods", "03_p2", "04_p1", "05_p4", "06_p3", "07_p7", "08_p6", "09_p5", "10_end"]

SCRIPTS = [(0x0900, 0x097F, "deva"), (0x0980, 0x09FF, "beng"), (0x0A00, 0x0A7F, "guru"), (0x0A80, 0x0AFF, "gujr"),
           (0x0B00, 0x0B7F, "orya"), (0x0B80, 0x0BFF, "taml"), (0x0C00, 0x0C7F, "telu"), (0x0C80, 0x0CFF, "knda"),
           (0x0D00, 0x0D7F, "mlym")]


def script_of(ch):
    c = ord(ch)
    for a, b, n in SCRIPTS:
        if a <= c <= b:
            return n
    return None


def wrap_indic(s):
    out, i = [], 0
    while i < len(s):
        sc = script_of(s[i])
        if sc:
            j = i
            while j < len(s) and (script_of(s[j]) == sc or (s[j] in "\u200c\u200d" )):
                j += 1
            out.append("{\\" + sc + " " + s[i:j] + "}")
            i = j
        else:
            out.append(s[i]); i += 1
    return "".join(out)


def esc(s):
    s = s.replace("\\", "\\textbackslash{}")
    for a, b in [("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"),
                 ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")]:
        s = s.replace(a, b)
    s = s.replace("\\textbackslash\\{\\}", "\\textbackslash{}")
    return s


# ---------------- citations ----------------
def load_refs():
    t = open(os.path.join(SRC, "10_end.html"), encoding="utf-8").read()
    block = re.search(r'<div class="refs">(.*?)</div>', t, re.S).group(1)
    items = [re.sub(r"\s+", " ", x).strip() for x in re.findall(r"<p>(.*?)</p>", block, re.S)]
    refs = []
    for it in items:
        txt = html.unescape(re.sub(r"<.*?>", "", it))
        m = re.match(r"(.+?)\s*\((\d{4})\)\.?\s*(.*)", txt)
        if not m:
            key = "cstt" if txt.startswith("Commission") else "tseng"
            refs.append({"key": key, "first": key, "year": "", "authors": txt, "rest": ""}); continue
        authors, year, rest = m.groups()
        first = re.split(r"[,(]", authors)[0].strip()
        refs.append({"key": f"{first.split()[0].lower()}{year}", "first": first, "year": year, "authors": authors, "rest": rest})
    return refs


REFS = load_refs()
KEYS = {r["key"]: r for r in REFS}
ORDER = []


def cite_key(surname, year):
    k = f"{surname.split()[0].lower()}{year}"
    if k in KEYS:
        if k not in ORDER:
            ORDER.append(k)
        return "\\cite{" + k + "}"
    return None


NAME = r"(?:[A-Z][\w'\-]+(?: [A-Z][\w'\-]+)?)"


def cites(s):
    # parenthetical: (Surname et al., 2020; Other and X, 2015)
    def par(m):
        inner = m.group(1)
        parts = [p.strip() for p in inner.split(";")]
        keys = []
        for p in parts:
            pre = re.match(r"([A-Za-z]+(?:,|$))\s*(.*)", p) if re.match(r"[A-Z][A-Za-z]+,\s*[A-Z]", p) else None
            if p == "SaT":
                continue
            if pre and not re.search(r"\d", pre.group(1)):
                p = pre.group(2)
            mm = re.match(rf"({NAME})(?: et al\.| (?:and|&) {NAME})?,? ((?:19|20)\d\d)$", p)
            if not mm:
                return m.group(0)
            c = cite_key(mm.group(1), mm.group(2))
            if not c:
                return m.group(0)
            keys.append(c[6:-1])
        return "\\cite{" + ",".join(keys) + "}"
    s = re.sub(r"\(((?:[A-Z][^()]*?(?:19|20)\d\d)(?:; ?[A-Z][^()]*?(?:19|20)\d\d)*)\)", par, s)

    # narrative: Surname et al. (2020, 2022)
    def nar(m):
        name, tail, years = m.group(1), m.group(2) or "", m.group(3)
        ks = []
        for y in re.split(r",\s*", years):
            c = cite_key(name, y.strip())
            if not c:
                return m.group(0)
            ks.append(c[6:-1])
        return f"{name}{tail}~\\cite{{{','.join(ks)}}}"
    s = re.sub(rf"({NAME})( et al\.| (?:and|&) {NAME})? \(((?:19|20)\d\d(?:, ?(?:19|20)\d\d)*)\)", nar, s)
    return s


# ---------------- cross references ----------------
def xrefs(s):
    s = re.sub(r"\bChapters (\d+) and (\d+)", r"Sections~\\ref{ch:\1} and~\\ref{ch:\2}", s)
    s = re.sub(r"\bChapters (\d+) to (\d+)", r"Sections~\\ref{ch:\1} to~\\ref{ch:\2}", s)
    s = re.sub(r"\bChapter (\d+)", r"Section~\\ref{ch:\1}", s)
    s = re.sub(r"\bCh\. (\d+)((?:, \d+)*)", lambda m: "Sec.~" + ", ".join("\\ref{ch:%s}" % x for x in [m.group(1)] + re.findall(r"\d+", m.group(2))), s)
    s = re.sub(r"\bSections? (\d+\.\d+(?:\.\d+)?)", r"Section~\\ref{s:\1}", s)
    s = re.sub(r"\bTables? (\d+\.\d+)(?: and (\d+\.\d+))?", lambda m: "Table~\\ref{t:%s}" % m.group(1) + (" and~\\ref{t:%s}" % m.group(2) if m.group(2) else ""), s)
    s = re.sub(r"\bFigures? (\d+\.\d+)(?: and (\d+\.\d+))?", lambda m: "Fig.~\\ref{f:%s}" % m.group(1) + (" and~\\ref{f:%s}" % m.group(2) if m.group(2) else ""), s)
    s = re.sub(r"\bchapters\b", "sections", s)
    s = re.sub(r"\bchapter\b", "section", s)
    s = re.sub(r"\bChapters\b", "Sections", s)
    return s


# ---------------- inline ----------------
def inline(h):
    h = re.sub(r"\s+", " ", h)
    # protect tags by converting to placeholders before escaping
    tokens = []

    def keep(x):
        tokens.append(x); return f"\x00{len(tokens)-1}\x00"
    h = re.sub(r'<span class="code">(.*?)</span>', lambda m: keep("\\path{" + html.unescape(re.sub(r"<.*?>", "", m.group(1))) + "}"), h)
    h = re.sub(r"<(b|strong)>(.*?)</\1>", lambda m: keep("\\textbf{") + m.group(2) + keep("}"), h)
    h = re.sub(r"<(em|i)>(.*?)</\1>", lambda m: keep("\\emph{") + m.group(2) + keep("}"), h)
    h = re.sub(r"<sub>(.*?)</sub>", lambda m: keep("\\textsubscript{") + m.group(1) + keep("}"), h)
    h = re.sub(r"<sup>(.*?)</sup>", lambda m: keep("\\textsuperscript{") + m.group(1) + keep("}"), h)
    h = re.sub(r"<br\s*/?>", lambda m: keep("\\newline "), h)
    h = re.sub(r"<.*?>", "", h)
    h = html.unescape(h).replace("\u00a0", " ")
    h = esc(h)
    h = re.sub(r"\x00(\d+)\x00", lambda m: tokens[int(m.group(1))], h)
    h = wrap_indic(h)
    h = h.replace('"', "\u201d")
    h = re.sub(r"(^|[\s(\[{/-])\u201d", "\\1\u201c", h)
    h = h.replace("\u201c", "``").replace("\u201d", "''")
    h = h.replace("'s'", "'s'")
    h = xrefs(cites(h))
    return h.strip()


# ---------------- tables ----------------
def plain_len(c):
    return len(html.unescape(re.sub(r"<.*?>", "", c)).strip())


def table(tab_html, cap_html, force=None):
    rows = re.findall(r"<tr([^>]*)>(.*?)</tr>", tab_html, re.S)
    parsed = []
    for attr, r in rows:
        cells = re.findall(r"<(th|td)([^>]*)>(.*?)</\1>", r, re.S)
        parsed.append((attr, cells))
    ncol = max(sum(int(re.search(r'colspan="(\d+)"', a).group(1)) if "colspan" in a else 1 for _, a, _ in cells) for _, cells in parsed)
    widths = [0] * ncol
    numeric = [True] * ncol
    for attr, cells in parsed:
        if len(cells) != ncol:
            continue
        for j, (tag, a, c) in enumerate(cells):
            L = plain_len(c)
            if tag == "td":
                widths[j] = max(widths[j], L)
                if 'class="n"' not in a:
                    numeric[j] = False
    heads = [0] * ncol
    for attr, cells in parsed:
        if len(cells) == ncol and all(t == "th" for t, _, _ in cells):
            for j, (t, a, c) in enumerate(cells):
                txt = html.unescape(re.sub(r"<.*?>", "", c)).strip()
                words = txt.split()
                heads[j] = max(heads[j], max([len(w) for w in words] + [0]), (len(txt) + 1) // 2 if len(txt) > max(widths[j], 6) else len(txt))
    CH, SEP = 3.75, 7.0
    long = [j for j in range(ncol) if widths[j] > 28 and not numeric[j]]
    def est(cols):
        return sum(max(widths[j], heads[j]) * CH + SEP for j in cols)
    rest = [j for j in range(ncol) if j not in long]
    if long:
        narrow_ok = est(rest) + len(long) * (85 + SEP) <= 250
    else:
        narrow_ok = est(range(ncol)) <= 250
    wide = force == "wide" or (force != "narrow" and not narrow_ok)
    spec = []
    for j in range(ncol):
        if j in long:
            spec.append("LONG")
        elif numeric[j]:
            spec.append("r")
        else:
            spec.append("l")
    W = 516.0 if wide else 252.0
    other = est(rest)
    if long:
        pw = max(60.0, min((W - 4 - other) / len(long) - SEP, max(widths[j] for j in long) * CH))
        spec = [f">{{\\raggedright\\arraybackslash}}p{{{pw:.0f}pt}}" if x == "LONG" else x for x in spec]
    env = "table*" if wide else "table"
    width = "\\textwidth" if wide else "\\columnwidth"
    lines = []
    m = re.match(r"\s*<b>Table (\d+\.\d+)\.</b>\s*(.*)", cap_html, re.S)
    label = m.group(1) if m else None
    captext = inline(m.group(2) if m else cap_html)
    lines.append(f"\\begin{{{env}}}[!t]\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{3.5pt}}")
    lines.append(f"\\caption{{{captext}}}" + (f"\\label{{t:{label}}}" if label else ""))
    lines.append(f"\\begin{{adjustbox}}{{max width={width}}}\\begin{{tabular}}{{@{{}}{''.join(spec)}@{{}}}}")
    lines.append("\\toprule")
    head_done = False
    for attr, cells in parsed:
        is_head = all(t == "th" for t, _, _ in cells)
        if not is_head and not head_done:
            lines.append("\\midrule"); head_done = True
        if 'class="sep"' in attr:
            lines.append("\\midrule")
        out = []
        for j, (tag, a, c) in enumerate(cells):
            txt = inline(c)
            span = re.search(r'colspan="(\d+)"', a)
            if is_head:
                plain = html.unescape(re.sub(r"<.*?>", "", c)).strip()
                words = txt.split(" ")
                if (not span and len(cells) == ncol and j not in long and len(words) > 1
                        and len(plain) > max(widths[j], 6)):
                    best = min(range(1, len(words)), key=lambda k: abs(len(" ".join(words[:k])) - len(" ".join(words[k:]))))
                    al = "r" if numeric[j] else "l"
                    cell = ("\\begin{tabular}[b]{@{}" + al + "@{}}\\textbf{" + " ".join(words[:best]) + "}\\\\\\textbf{"
                            + " ".join(words[best:]) + "}\\end{tabular}")
                    out.append(f"\\multicolumn{{1}}{{{al}}}{{{cell}}}" if numeric[j] else cell)
                    continue
                txt = "\\textbf{" + txt + "}" if txt else ""
                if span:
                    txt = f"\\multicolumn{{{span.group(1)}}}{{c}}{{{txt}}}"
                elif numeric[j] and j < ncol:
                    txt = f"\\multicolumn{{1}}{{r}}{{{txt}}}" if j not in long else txt
            elif span:
                txt = f"\\multicolumn{{{span.group(1)}}}{{l}}{{{txt}}}"
            out.append(txt)
        row = " & ".join(out) + " \\\\"
        if 'class="hl"' in attr:
            row = "\\rowcolor{hl} " + row
        lines.append(row)
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}\\end{adjustbox}")
    lines.append(f"\\end{{{env}}}")
    return "\n".join(lines)


def figure(fig_html):
    src = re.search(r'src="\.\./figs/([^"]+)"', fig_html).group(1)
    raw = re.search(r"<figcaption>(.*?)</figcaption>", fig_html, re.S).group(1)
    m = re.match(r"\s*<b>Figure (\d+\.\d+)\.</b>\s*(.*)", raw, re.S)
    return (f"\\begin{{figure}}[!t]\\centering\n\\includegraphics[width=\\columnwidth]{{figs/{src}}}\n"
            f"\\caption{{{inline(m.group(2))}}}\\label{{f:{m.group(1)}}}\n\\end{{figure}}")


def strip_num(t):
    return re.sub(r"^(\d+(\.\d+)*)\s+", "", t)


def convert(text):
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    # pair table captions with tables (caption may precede or follow)
    out = []
    pos = 0
    pat = re.compile(r"<h1[^>]*>(.*?)</h1>|<h2[^>]*>(.*?)</h2>|<h3[^>]*>(.*?)</h3>|<h4[^>]*>(.*?)</h4>|"
                     r"<p class=\"tcap\">(.*?)</p>\s*(<table.*?</table>)|(<table.*?</table>)\s*<p class=\"tcap\">(.*?)</p>|"
                     r"(<figure.*?</figure>)|<p class=\"eq\">(.*?)</p>|<p[^>]*>(.*?)</p>|<(ul|ol)[^>]*>(.*?)</\12>|"
                     r"<div class=\"rank\">(.*?</div>)\s*</div>|(<table.*?</table>)", re.S)
    for m in pat.finditer(text):
        g = m.groups()
        if g[0] is not None:
            t = re.sub(r'<span class="num">(\d+)</span>', r"\1 ", g[0])
            num = re.match(r"\s*(\d+)\s", re.sub(r"<.*?>", "", t))
            title = inline(strip_num(re.sub(r"<.*?>", "", t).strip()))
            title = re.sub(r"^Appendix [A-C]\.?\s*", "", title)
            lab = f"\\label{{ch:{num.group(1)}}}" if num else ""
            out.append(f"\n\\section{{{title}}}{lab}\n")
        elif g[1] is not None:
            raw = re.sub(r"<.*?>", "", g[1]).strip()
            num = re.match(r"(\d+\.\d+)\s", raw)
            out.append(f"\n\\subsection{{{inline(strip_num(raw))}}}" + (f"\\label{{s:{num.group(1)}}}" if num else "") + "\n")
        elif g[2] is not None:
            raw = re.sub(r"<.*?>", "", g[2]).strip()
            num = re.match(r"(\d+\.\d+\.\d+)\s", raw)
            out.append(f"\n\\subsubsection{{{inline(strip_num(raw))}}}" + (f"\\label{{s:{num.group(1)}}}" if num else "") + "\n")
        elif g[3] is not None:
            out.append(f"\n\\paragraph{{{inline(g[3])}}}\n")
        elif g[4] is not None:
            out.append(table(g[5], g[4]))
        elif g[6] is not None:
            out.append(table(g[6], g[7]))
        elif g[8] is not None:
            out.append(figure(g[8]))
        elif g[9] is not None:
            out.append("%EQ " + g[9])
        elif g[10] is not None:
            out.append(inline(g[10]) + "\n")
        elif g[11] is not None:
            env = "itemize" if g[11] == "ul" else "enumerate"
            items = re.findall(r"<li[^>]*>(.*?)</li>", g[12], re.S)
            out.append(f"\\begin{{{env}}}\n" + "\n".join("\\item " + inline(i) for i in items) + f"\n\\end{{{env}}}")
        elif g[13] is not None:
            rs = re.findall(r'<div class="r">(\d)</div><div class="s">(.*?)</div><div>(.*?)</div>', g[13], re.S)
            out.append("\\begin{enumerate}\n" + "\n".join(f"\\item \\textbf{{{inline(s)}.}} {inline(d)}" for _, s, d in rs) + "\n\\end{enumerate}")
        elif g[14] is not None:
            out.append(longtable(g[14]))
    return "\n".join(out)


def longtable(tab_html):
    """Appendix tables: a one-column-mode longtable that can break across pages."""
    t = table(tab_html, "", force="wide")
    spec = re.search(r"\\begin\{tabular\}\{(.*)\}\n", t).group(1)
    body = t[t.index("\\toprule"):t.index("\\bottomrule")]
    body = body.replace("\\midrule", "\\midrule\\endhead", 1)
    return ("{\\footnotesize\\setlength{\\tabcolsep}{4pt}\n\\begin{longtable}{" + spec + "}\n" + body +
            "\\bottomrule\n\\end{longtable}}")


if __name__ == "__main__":
    for p in PARTS:
        t = open(os.path.join(SRC, p + ".html"), encoding="utf-8").read()
        if p == "10_end":
            t = re.sub(r'<h1 id="refs">.*?</div>', "", t, flags=re.S)
        open(os.path.join(OUT, p + ".tex"), "w", encoding="utf-8").write(convert(t))
    # bibliography in order of first citation
    rest = [r["key"] for r in REFS if r["key"] not in ORDER]
    with open(os.path.join(OUT, "refs.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{thebibliography}{99}\n")
        for k in ORDER + rest:
            r = KEYS[k]
            if r["year"]:
                f.write(f"\\bibitem{{{k}}} {wrap_indic(esc(r['authors']))} ({r['year']}). {wrap_indic(esc(r['rest']))}\n")
            else:
                f.write(f"\\bibitem{{{k}}} {esc(r['authors'])}\n")
        f.write("\\end{thebibliography}\n")
    print("cited", len(ORDER), "uncited", rest)
