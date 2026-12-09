"""Mandatory Bambu Studio JSON boundary; owned capsule records use YAML.

BambuStudio bbs_3mf.cpp reads project_settings.config and filament_sequence.json;
PartPlate::load_pattern_box_data reads plate bounding boxes; Preset.cpp reads
filament/machine profiles as JSON. See this component README for primary sources.
"""
from pathlib import Path
import runpy

_CODEC = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'metaclaw_core' / 'external_json.py'))
loads = _CODEC['loads']
dumps = _CODEC['dumps']


def write_profile(path, value):
    """Create a new vendor-importable profile, never edit installed presets."""
    path = Path(path)
    if path.suffix != '.json' or path.is_symlink():
        raise ValueError('Bambu profile export requires a new .json file')
    text = dumps(value)
    with path.open('x', encoding='utf8', newline='\n') as handle:
        handle.write(text)
    return path
