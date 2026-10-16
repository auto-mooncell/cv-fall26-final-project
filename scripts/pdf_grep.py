"""Print lines of a PDF's text that match a regex, with a little context."""
import re
import sys

from pypdf import PdfReader

pdf, pattern = sys.argv[1], re.compile(sys.argv[2], re.I)
context = int(sys.argv[3]) if len(sys.argv) > 3 else 2
for pno, page in enumerate(PdfReader(pdf).pages, 1):
    lines = (page.extract_text() or "").splitlines()
    for i, line in enumerate(lines):
        if pattern.search(line):
            lo, hi = max(0, i - context), min(len(lines), i + context + 1)
            print(f"--- p{pno} l{i}")
            print("\n".join(lines[lo:hi]))
