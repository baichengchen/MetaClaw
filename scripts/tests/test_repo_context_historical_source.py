"""Narrow discovery policy tests; no archive evidence/authenticity tests."""
from scripts import repo_context as subject


TREE='research/artifacts/rfic-whitebox-v2-20261002/source-checkpoint/source'


def package(root,path):
    directory=root/path;directory.mkdir(parents=True)
    for name,value in {'README.md':'# Retained fixture\n','__init__.py':'','implementation.py':'VALUE=1\n'}.items():
        (directory/name).write_text(value,encoding='utf-8')


def discover(root,managed=('research','python')):
    return subject.discover_unregistered_components(root=root,managed_roots=managed,registered_paths=[])


def test_named_historical_packages_are_not_live_components(tmp_path):
    package(tmp_path,TREE+'/python/metaclaw_core/rfdesign')
    package(tmp_path,TREE+'/python/metaclaw_solvers/rfic_array')
    assert discover(tmp_path)==[]
    assert subject._component_discovery_errors(discover(tmp_path),strict=True)==[]
    rows=subject._historical_source_classifications(tmp_path)
    assert rows==[{'path':TREE,'owner':'rfic_array_design','role':'historical_source_snapshot',
        'reason':'Immutable copied implementation retained as evidence, not an independent live component',
        'reference':'research/artifacts/rfic-whitebox-v2-20261002/source-checkpoint/manifest.json'}]


def test_adjacent_and_live_packages_remain_strict_discoveries(tmp_path):
    package(tmp_path,TREE+'/python/metaclaw_core/rfdesign')
    others=['research/artifacts/rfic-whitebox-v2-20261002/source-checkpoint/active_package',
            TREE+'-other/package','research/new_research_package','python/new_live_package']
    for path in others:package(tmp_path,path)
    rows=discover(tmp_path)
    assert {r['path'] for r in rows}==set(others)
    assert subject._component_discovery_errors(rows,strict=False)==[]
    assert len(subject._component_discovery_errors(rows,strict=True))==4


def test_same_directory_name_elsewhere_is_not_excluded_and_required_markers_remain(tmp_path):
    package(tmp_path,'research/unrelated/source-checkpoint/source/package')
    required=tmp_path/'research/active';required.mkdir(parents=True)
    (required/'AGENTS.md').write_text('Active boundary',encoding='utf-8')
    rows=discover(tmp_path)
    assert {r['path'] for r in rows}=={'research/unrelated/source-checkpoint/source/package','research/active'}
    assert len(subject._component_discovery_errors(rows,strict=False))==1
    assert len(subject._component_discovery_errors(rows,strict=True))==2


def test_explicit_managed_root_inside_named_snapshot_retains_historical_role(tmp_path):
    path=TREE+'/python/metaclaw_core/rfdesign';package(tmp_path,path)
    assert discover(tmp_path,managed=[path])==[]


def test_source_only_clone_requires_no_archive_files(tmp_path):
    assert discover(tmp_path)==[]
    assert subject._historical_source_classifications(tmp_path)==[]
