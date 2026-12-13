"""Inline figures into the report page: every src="fig/NAME.png" in TEMPLATE becomes a data: URI.

Usage: python build_page.py TEMPLATE.html FIGDIR OUT.html
"""
import base64
import re
import sys
from pathlib import Path

tpl, figdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
html = tpl.read_text()


def inline(m):
    p = figdir / m.group(1)
    return 'src="data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode() + '"'


html = re.sub(r'src="fig/([^"]+\.png)"', inline, html)
out.write_text(html)
print(f"{out}: {len(html) / 1e6:.2f} MB")
