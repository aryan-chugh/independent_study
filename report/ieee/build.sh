set -e
cd "$(dirname "$0")"
# body/*.tex is the edited source. regen_from_html.sh rebuilds it from the HTML and would overwrite those edits.
for i in 1 2 3; do xelatex -interaction=nonstopmode main.tex >/dev/null 2>&1 || true; done
grep -E "^!|Missing character|undefined" main.log | sort | uniq -c | head -20
python -c "import fitz;print('pages',fitz.open('main.pdf').page_count)" 2>/dev/null || /c/Users/dell/AppData/Local/Programs/Python/Python310/python.exe -c "import fitz;print('pages',fitz.open('main.pdf').page_count)"
