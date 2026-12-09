"""Owned workspace worker/storage protocol; legacy files are read-only."""
from pathlib import Path
from metaclaw_core import yaml_io

SCHEMA='metaclaw.native-workspace-storage/2'


def selected(path, *, original=False):
    path=Path(path)
    if path.suffix != '.yaml':raise ValueError('Current workspace records require YAML paths')
    return path.with_suffix('.json') if original and not path.exists() and not path.is_symlink() else path


def read(path, *, original=False):
    path=selected(path,original=original)
    value=yaml_io.read_yaml(path)
    if path.suffix=='.json':
        if type(value) is not dict or 'storage_schema' in value:raise ValueError('Original workspace mapping required')
        return value
    if (type(value) is not dict or set(value)!={'storage_schema','encoding','payload'}
            or value['storage_schema']!=SCHEMA or value['encoding']!='yaml-v2'
            or type(value['payload']) is not dict):
        raise ValueError('Current workspace YAML envelope required')
    return value['payload']


def write(path,value):
    if type(value) is not dict:raise ValueError('Workspace record must be a mapping')
    return yaml_io.write_yaml(path,{'storage_schema':SCHEMA,'encoding':'yaml-v2','payload':value},overwrite=True)


def inventory(root, name):
    """One selected record per folder, never hide an invalid current document."""
    folders={p.parent for suffix in ('yaml','json') for p in Path(root).glob(f'*/{name}.{suffix}')}
    return [selected(folder/(name+'.yaml'),original=True) for folder in sorted(folders)]
