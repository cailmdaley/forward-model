"""Inline the figures into tapestry.html (one self-contained file) beside the fiber."""
import base64, re, sys, pathlib
src = pathlib.Path(__file__).with_name('tapestry_src.html').read_text()
figs = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
src = src.replace('[[size-alignment-paper]]', 'the size–alignment paper')
def sub(m):
    return 'data:image/png;base64,' + base64.b64encode((figs / m.group(1)).read_bytes()).decode()
out.write_text(re.sub(r'@@([\w.]+\.png)', sub, src))
print(out, out.stat().st_size // 1024, 'kB')
