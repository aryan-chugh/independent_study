"""Assemble the report parts into one HTML file and print it to PDF with headless Chrome.
Pass 1 prints, pass 2 fills the contents page numbers found in pass 1 and prints again."""
import os, re, subprocess, sys
import fitz

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = r"C:/Program Files/Google/Chrome/Application/chrome.exe"
PARTS = ["00_front.html", "01_intro.html", "02_methods.html", "03_p2.html", "04_p1.html", "05_p4.html",
         "06_p3.html", "07_p7.html", "08_p6.html", "09_p5.html", "10_end.html"]
OUT_HTML = os.path.join(HERE, "report.html")
OUT_PDF = os.path.join(HERE, "..", "Dubbing_NPTEL_Final_Report.pdf")


def sort_refs(html):
    m = re.search(r'(<div class="refs">)(.*?)(</div>)', html, re.S)
    items = re.findall(r"<p>.*?</p>", m.group(2), re.S)
    items.sort(key=lambda s: re.sub(r"<.*?>", "", s).lower())
    return html[:m.start(2)] + "\n" + "\n".join(items) + "\n" + html[m.end(2):]


def assemble(pages=None):
    body = "\n".join(open(os.path.join(HERE, p), encoding="utf-8").read() for p in PARTS)
    body = sort_refs(body)
    body = body.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    if pages:
        def fill(m):
            title = m.group(1)
            key = re.sub(r"&nbsp;|<.*?>", " ", title)
            key = re.sub(r"\s+", " ", key).strip()
            pg = pages.get(key, "")
            return f'<li class="ch"><span class="t">{title}</span><span class="pg">{pg}</span></li>'
        body = re.sub(r'<li class="ch"><span class="t">(.*?)</span></li>', fill, body)
    html = ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Dubbing NPTEL Lectures into Indian Languages'
            '</title><link rel="stylesheet" href="style.css"></head><body>' + body + "</body></html>")
    open(OUT_HTML, "w", encoding="utf-8").write(html)


def print_pdf():
    url = "file:///" + OUT_HTML.replace("\\", "/")
    r = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={os.path.abspath(OUT_PDF)}", "--virtual-time-budget=8000", url],
                       capture_output=True, text=True, timeout=240)
    if not os.path.exists(OUT_PDF):
        print(r.stderr); sys.exit(1)


def find_pages():
    toc = re.findall(r'<li class="ch"><span class="t">(.*?)</span>', open(os.path.join(HERE, "00_front.html"), encoding="utf-8").read())
    keys = [re.sub(r"\s+", " ", re.sub(r"&nbsp;|<.*?>", " ", t)).strip() for t in toc]
    doc = fitz.open(OUT_PDF)
    texts = [re.sub(r"\s+", " ", p.get_text()) for p in doc]
    ci = next(i for i, t in enumerate(texts) if 'Contents' in t[:300] and 'Appendix C' in t)
    pages, start = {}, ci + 1
    for k in keys:
        title = re.sub(r"^(\d+|Appendix [A-C])\s+", "", k)
        title = title.replace("&rho;", "\u03c1")
        for i in range(start, len(texts)):
            head = texts[i][:400]
            if title[:40] in head:
                pages[k] = i + 1
                start = i
                break
    missing = [k for k in keys if k not in pages]
    if missing:
        print("not found:", missing)
    return pages, doc.page_count


if __name__ == "__main__":
    assemble()
    print_pdf()
    pages, n = find_pages()
    assemble(pages)
    print_pdf()
    print("pages:", n, pages)
