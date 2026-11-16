"""Entry point for the 2-D wildfire propagation dashboard.

Local:    panel serve app.py --show
Browser:  panel convert app.py --to pyodide-worker   (see scripts/build_site.py)
"""
import panel as pn

from wildfire_sim.dashboard import create_app

create_app().servable(title="2-D Wildfire Propagation (ADI + fuel feedback)")
