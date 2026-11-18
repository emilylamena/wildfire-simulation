"""Build the static GitHub Pages site (Pyodide + Web Worker, no server).

    python scripts/build_site.py            # writes ./site
    python -m http.server -d site 8000      # preview at http://localhost:8000

Steps
1. Build the `wildfire_sim` wheel from src/.
2. `panel convert app.py --to pyodide-worker`: emits app.html (UI) + app.js
   (Web Worker that boots Pyodide, micropip-installs the requirements and runs
   app.py). Panel packs the local wheel into app.resources.zip.
3. Add index.html (redirect) and .nojekyll.
"""
import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "site")
STAGE = os.path.join(ROOT, "build_web")
# Pyodide packages needed at runtime (panel + bokeh are added by panel convert)
REQUIREMENTS = ["numpy", "pillow", "contourpy", "xyzservices"]


def run(cmd, cwd=ROOT):
    print("+", " ".join(cmd), flush=True)
    # PYTHONUTF8=1: panel convert reads app.py with the platform default encoding,
    # which is cp1252 on Windows and chokes on the UI's unicode symbols (°, ², ·).
    subprocess.run(cmd, cwd=cwd, check=True, env=dict(os.environ, PYTHONUTF8="1"))


def main():
    for d in (SITE, STAGE):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)

    run([sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "-q", "-w", STAGE])
    wheel = os.path.basename(glob.glob(os.path.join(STAGE, "wildfire_sim-*.whl"))[0])
    shutil.copy(os.path.join(ROOT, "app.py"), STAGE)

    # panel convert verifies local wheel paths relative to the working dir
    panel = [sys.executable, "-m", "panel"]
    run(panel + ["convert", "app.py", "--to", "pyodide-worker", "--out", SITE,
                 "--title", "2-D Wildfire Propagation",
                 "--requirements", *REQUIREMENTS, f"./{wheel}"], cwd=STAGE)

    with open(os.path.join(SITE, "index.html"), "w", encoding="utf-8") as f:
        f.write('<!doctype html><meta charset="utf-8"><title>2-D Wildfire Propagation</title>'
                '<meta http-equiv="refresh" content="0; url=app.html">'
                '<a href="app.html">Open the wildfire simulation</a>\n')
    open(os.path.join(SITE, ".nojekyll"), "w").close()
    shutil.rmtree(STAGE, ignore_errors=True)
    print("Site written to", SITE)


if __name__ == "__main__":
    main()
