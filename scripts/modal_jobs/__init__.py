"""BoundaryGlimmer on Modal: H200/B200 eval and Halo training runners.

Run each script by path with the venv's Python (it has the ``modal`` client)::

    <data folder>/.venv/Scripts/python.exe scripts/modal_jobs/eval_agentdojo.py --help   # <data folder>: boundary_glimmer.paths

``--dry-run`` validates the arguments, prints the resolved plan and exits 0 without the network,
Modal or any spend. ``common.py`` holds the plumbing the scripts share.
"""
