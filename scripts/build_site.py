"""Build the static GitHub Pages site (Pyodide in a Web Worker, no server).

    python scripts/build_site.py            # writes ./site
    python -m http.server -d site 8000      # preview at http://localhost:8000

1. Build a wheel of wildfire_sim from src/.
2. `panel convert app.py --to pyodide-worker` writes app.html (the page) and app.js (the
   worker that starts Pyodide, installs the packages and runs app.py). Panel packs the
   wheel into app.resources.zip.
3. Add index.html (redirect to app.html) and .nojekyll.
"""
import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository folder
SITE = os.path.join(ROOT, "site")                  # output
STAGE = os.path.join(ROOT, "build_web")            # temporary working folder
# Packages the browser installs (panel and bokeh are added by panel convert).
# panel-material-ui 0.17+ needs Panel 1.10 / Bokeh 3.10, and micropip won't pick an
# older version on its own, so it is pinned.
REQUIREMENTS = ["numpy", "pillow", "contourpy", "xyzservices", "panel-material-ui==0.16.7"]


def run(cmd, cwd=ROOT):
    """Run a command and stop if it fails."""
    print("+", " ".join(cmd), flush=True)
    # PYTHONUTF8=1 because on Windows panel convert would read app.py as cp1252 and
    # fail on the symbols in the interface (°, ², ·)
    subprocess.run(cmd, cwd=cwd, check=True, env=dict(os.environ, PYTHONUTF8="1"))


def main():
    for d in (SITE, STAGE):
        shutil.rmtree(d, ignore_errors=True)       # start clean
        os.makedirs(d)

    run([sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "-q", "-w", STAGE])   # step 1
    wheel = os.path.basename(glob.glob(os.path.join(STAGE, "wildfire_sim-*.whl"))[0])
    shutil.copy(os.path.join(ROOT, "app.py"), STAGE)   # panel convert wants the wheel next to app.py

    run([sys.executable, "-m", "panel", "convert", "app.py", "--to", "pyodide-worker",
         "--out", SITE, "--title", "2-D Wildfire Propagation",
         "--requirements", *REQUIREMENTS, f"./{wheel}"], cwd=STAGE)               # step 2

    # Panel 1.9.4 itself asks for "panel-material-ui>=0.10", and micropip answers that with the
    # newest release (0.17+, which needs Panel 1.10) even though the pin is in the same list.
    # Installing the pinned version first, on its own, means Panel's request is already met.
    worker = os.path.join(SITE, "app.js")
    with open(worker, encoding="utf-8") as f:
        js = f.read()
    main_install = "      await micropip.install(["
    assert js.count(main_install) == 1, "panel convert changed app.js; update this step"
    js = js.replace(main_install, "      await micropip.install('panel-material-ui==0.16.7', deps=False);\n"
                    + main_install)
    with open(worker, "w", encoding="utf-8") as f:
        f.write(js)

    with open(os.path.join(SITE, "index.html"), "w", encoding="utf-8") as f:     # step 3
        f.write('<!doctype html><meta charset="utf-8"><title>2-D Wildfire Propagation</title>'
                '<meta http-equiv="refresh" content="0; url=app.html">'
                '<a href="app.html">Open the wildfire simulation</a>\n')
    open(os.path.join(SITE, ".nojekyll"), "w").close()   # tell GitHub Pages not to run Jekyll
    shutil.rmtree(STAGE, ignore_errors=True)       # remove the temporary folder
    print("Site written to", SITE)


if __name__ == "__main__":
    main()
