set -e
cd "$(dirname "$0")"
PY=/c/Users/dell/AppData/Local/Programs/Python/Python310/python.exe
$PY convert.py >/dev/null && $PY post.py && $PY trim.py && $PY fixrefs.py
for i in 1 2 3; do xelatex -interaction=nonstopmode main.tex >/dev/null 2>&1 || true; done
grep -E "^!|Missing character|undefined" main.log | sort | uniq -c | head -20
$PY -c "import fitz;print('pages',fitz.open('main.pdf').page_count)"
