"""Uji halaman di Chromium: buka semua menu, catat error konsol, simpan tangkapan layar. python tests/shoot.py <folder frontend> <keluaran>"""
import sys, threading, functools, http.server
from playwright.sync_api import sync_playwright
root, out = sys.argv[1:3]; only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
class Q(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Q, directory=root)); threading.Thread(target=srv.serve_forever, daemon=True).start()
pages = "ringkasan cuaca prakiraan debit potensi peta historis eda model eksperimen tuning evaluasi metodologi unduh tentang".split(); bad = []
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome")
    for name, w, h in (("d", 1440, 900), ("m", 390, 844)):
        pg = b.new_page(viewport=dict(width=w, height=h)); cur = [""]
        pg.on("console", lambda m: m.type == "error" and "ERR_" not in m.text and bad.append((name, cur[0], m.text[:200]))); pg.on("pageerror", lambda e: bad.append((name, cur[0], str(e)[:200])))
        for k in only or pages:
            cur[0] = k; pg.goto(f"http://127.0.0.1:{srv.server_port}/index.html#{k}"); pg.wait_for_timeout(1500)
            ov = pg.evaluate("document.documentElement.scrollWidth-innerWidth"); ov > 1 and bad.append((name, k, f"melebar {ov}px")); e = pg.query_selector(".err"); e and bad.append((name, k, e.inner_text()))
            pg.screenshot(path=f"{out}/{name}_{k}.png", full_page=True)
print("MASALAH:" if bad else "Semua halaman bersih", *bad, sep="\n")
