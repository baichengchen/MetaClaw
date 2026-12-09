"""Portable native-format metadata fixtures; vectors are deliberately synthetic."""
from pathlib import Path
import json
import tempfile
import pytest
from simulation.adapters.hfss_construction import coax_saved_fields as saved, quantities
from simulation.adapters.hfss_construction import coax_field_loss as native
from simulation.test_hfss_coax_field_loss import Native, app

FREQUENCIES = [1e8, 2e9, 4e9, 6e9, 8e9, 1e10, 1.2e10, 1.4e10]


def native_database(project):
    """Construct the exact metadata schema, never a solved/native field fixture."""
    results = project.parent/(project.stem+'.aedtresults')
    results.mkdir(parents=True, exist_ok=True)
    pairs = list(zip(range(203,211), reversed(FREQUENCIES)))
    rows = ["$begin 'BlockMapName'", "FileHeader='SolutionBlock1'",
        "'SolutionKey(SimSetup=48, Instance=\\'SetupDefinition\\', Solution=-1, VersionID=62)'='SolutionBlock8'",
        "'SolutionKey(SimSetup=48, Instance=\\'SolutionDefinition\\', Solution=58, VersionID=62)'='SolutionBlock6'",
        "$end 'BlockMapName'", "$begin 'SolutionBlock8'", 'SimSetupID=48',
        "SimSetupName='coax_full_network'", 'VersionID=62', "$end 'SolutionBlock8'",
        "$begin 'SolutionBlock1'", "CircuitName='HFSSDesign1'", 'VersionID=62',
        "$begin 'VariationIDs'", "Map(V='', ID=51)", "$end 'VariationIDs'", "$end 'SolutionBlock1'",
        "$begin 'SolutionBlock6'", "SolutionName='ObservationFields'", 'SolutionID=58', 'V=62',
        'IsImported=false', 'IsTable=false', "$begin 'States'", 'F(VID=51, Ver=62)', "$end 'States'",
        "$begin 'Definition'", 'Frequencies('+', '.join(str(int(f)) for f in FREQUENCIES)+')',
        "$end 'Definition'", "$begin 'Fields'",
        'IDDblMap('+', '.join(str(v) for pair in pairs for v in [pair[0],int(pair[1])])+')',
        "$begin 'DataMap'", 'VID=51', 'Ver=62']
    rows.extend("F(DblID="+str(i)+", Dir='DV51_S58_V62_F"+str(i)+"/')" for i,_ in pairs)
    rows.extend(["$end 'DataMap'", "$end 'Fields'", "$end 'SolutionBlock6'"])
    database = results/'HFSSDesign1.asol'; database.write_text('\n'.join(rows)+'\n')
    for index, frequency in pairs:
        folder = results/'HFSSDesign1.results'/('DV51_S58_V62_F'+str(index)); folder.mkdir(parents=True)
        text = '\n'.join(["$begin 'Header'", 'NumSources=2', 'BigEndian=false', "DataFormat='BINARY'",
            "DataPrecision='Float'", 'Frequency='+str(int(frequency)),
            "Source_1='Port_1__Mode_1'", "Source_2='Port_2__Mode_1'", "$end 'Header'"])
        (folder/'fields.evtrs').write_text(text+'\n')
        for source in range(2):
            (folder/('fields.evtrs_'+str(source))).write_bytes(b'SYNTHETIC-NOT-NATIVE-FIELD-DATA')
        (folder/'fields.evtrs_hyd').write_bytes(b'synthetic unrelated auxiliary metadata')
    return database


@pytest.fixture
def fixture():
    root = Path(__file__).parents[2]/'tmp'; root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-saved-fields-', dir=root) as directory:
        project = Path(directory)/'CanonicalDesign.aedt'; project.write_text('synthetic metadata-only fixture')
        database = native_database(project)
        yield project, database


def observe(project):
    return saved.observe_database(project, FREQUENCIES, quantities=quantities, identity=saved.C26_IDENTITY)


def test_complete_eight_field_map_uses_pinned_explicit_hz_and_one_to_one_vectors(fixture):
    project, database = fixture
    result = observe(project)
    assert result['verified'] and result['frequencies_hz'] == FREQUENCIES
    assert result['unit_authority']['input_units'] == 'Hz'
    assert result['unit_authority']['version'] == '1.0.1'
    assert len(result['fields']) == 8 and all(len(v['source_vectors']) == 2 for v in result['fields'])
    assert not result['physical_qualified'] and not result['precision_interpretation_verified']
    database.write_text(database.read_text().replace('14000000000','1.4000000000000000e10'))
    assert observe(project)['frequencies_hz'] == FREQUENCIES
    database.write_text(database.read_text().replace('VID=51','VID=51.0').replace('ID=51)','ID=51.0)')
        .replace('VersionID=62','VersionID=62.0').replace('Ver=62','Ver=62.0'))
    assert observe(project)['frequencies_hz'] == FREQUENCIES


@pytest.mark.parametrize('old,new', [
    ('Frequencies(100000000,','Frequencies(100000001,'),
    ('203, 14000000000','203, 14000000001'),
    ('203, 14000000000','203, nan'), ('203, 14000000000','203, 1e-999'),
    ('203, 14000000000, 204, 12000000000','203, 14000000000'),
    ('203, 14000000000','203, 14000000000, 999, 15000000000'),
    ('204, 12000000000','204, 14000000000'), ('204, 12000000000','203, 12000000000'),
    ("SolutionName='ObservationFields'","SolutionName='Foreign'"),
    ('SolutionID=58','SolutionID=59'), ('V=62','V=63'),
    ("Map(V='', ID=51)","Map(V='foreign', ID=51)"),
    ("F(DblID=203, Dir='DV51_S58_V62_F203/')","F(DblID=203, Dir='../foreign/')"),
    ("F(DblID=203, Dir='DV51_S58_V62_F203/')",''),
    ("F(DblID=203, Dir='DV51_S58_V62_F203/')","F(DblID=204, Dir='DV51_S58_V62_F203/')"),
    ("$end 'BlockMapName'", "'SolutionKey(SimSetup=48, Instance=\\'SolutionDefinition\\', Solution=58, VersionID=62)'='Foreign'\n$end 'BlockMapName'"),
])
def test_changed_missing_extra_duplicate_nonfinite_underflow_or_foreign_database_refuses(fixture,old,new):
    project,database=fixture; text=database.read_text(); assert old in text
    database.write_text(text.replace(old,new,1))
    with pytest.raises(ValueError): observe(project)


def test_duplicate_native_blocks_and_changed_header_vector_source_and_extra_field_refuse(fixture):
    project,database=fixture; text=database.read_text()
    database.write_text(text+"$begin 'SolutionBlock6'\n$end 'SolutionBlock6'\n")
    with pytest.raises(ValueError): observe(project)
    database.write_text(text)
    folder=database.parent/'HFSSDesign1.results/DV51_S58_V62_F203'
    target=folder/'fields.evtrs'; original=target.read_text()
    for old,new in [('14000000000','14000000001'),('14000000000','nan'),('14000000000','1e-999'),
        ("Source_2='Port_2__Mode_1'","Source_2='Foreign'"),('NumSources=2','NumSources=3')]:
        target.write_text(original.replace(old,new))
        with pytest.raises(ValueError): observe(project)
    target.write_text(original)
    extra=folder/'fields.evtrs_2'; extra.write_bytes(b'extra')
    with pytest.raises(ValueError): observe(project)
    extra.unlink(); missing=folder/'fields.evtrs_1'; missing.unlink()
    with pytest.raises(ValueError): observe(project)
    missing.write_bytes(b'synthetic')
    extra_folder=folder.parent/'DV51_S58_V62_F999'; extra_folder.mkdir()
    with pytest.raises(ValueError): observe(project)


@pytest.mark.parametrize('ranges', [['2000000000'], [2e9], None, ['unknown-format']])
def test_unknown_solve_range_is_only_raw_diagnostic_with_fresh_complete_database(fixture,ranges):
    project,_=fixture; module=Native(); module.ranges=ranges
    raw=project.parent/'raw-frequency.jsonl'
    result=native.observe_saved_frequency(app(module),'coax_full_network : ObservationFields',2e9,
        quantities=quantities,raw_events_path=raw,database_project_path=project,
        expected_frequencies_hz=FREQUENCIES)
    assert result['verified']and result['database']['verified']
    assert result['GetSolveRangeInfo_unit_interpretation_verified']is False
    assert repr(ranges) in raw.read_text()
    assert json.loads(raw.read_text().splitlines()[-1])['method']=='GetSolveRangeInfo'
    with pytest.raises(ValueError):
        native.observe_saved_frequency(app(module),'coax_full_network : ObservationFields',2e9+1,
            quantities=quantities,raw_events_path=raw,database_project_path=project,
            expected_frequencies_hz=FREQUENCIES)
