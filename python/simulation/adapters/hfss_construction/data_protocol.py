"""Source facade; sealed workers receive the exact standalone native codec.

``batch_bootstrap.stage_protocol`` replaces this import-only facade in a fresh
snapshot with the canonical stdlib-only module before sealing its inventory.
"""
from metaclaw_hfss.runtime.native_protocol import *  # noqa: F403

