"""Inline figs/*.png as base64 into tapestry_src.html -> the fiber's tapestry.html"""
import base64, re, sys
out = sys.argv[1]
s = open('tapestry_src.html').read()
s = re.sub(r'\{\{(\w+)\}\}', lambda m: 'data:image/png;base64,' + base64.b64encode(open('figs/%s.png' % m.group(1), 'rb').read()).decode(), s)
open(out, 'w').write(s); print(out, len(s))
