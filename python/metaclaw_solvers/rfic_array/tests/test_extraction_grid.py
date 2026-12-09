"""Synthetic lossless-grid controls; no PCell, extractor or solver invocation."""
from copy import deepcopy
import json

import pytest

from metaclaw_solvers.rfic_array import extraction_grid as grid


@pytest.fixture
def sample(tmp_path):
    pya=pytest.importorskip('pya')
    deck=tmp_path/'synthetic_deck';(deck/'rule_decks').mkdir(parents=True)
    (deck/'rule_decks/bjt_derivations.lvs').write_text('\n'.join(grid.RULES)+'\n',encoding='utf-8')
    layout=pya.Layout();layout.dbu=.005
    top=layout.create_cell('TOP');child=layout.create_cell('CHILD')
    metal=layout.layer(8,0)
    polygon=pya.Polygon(pya.Box(-100,-60,100,80))
    polygon.insert_hole(pya.Box(-20,-10,30,25))
    child.shapes(metal).insert(polygon)
    child.shapes(layout.layer(33,0)).insert(pya.Box(-7,-90,7,90))
    text=pya.Text('C_ANCHOR',pya.Trans(1,-70,50));text.size=20
    child.shapes(layout.layer(8,25)).insert(text)
    top.insert(pya.CellInstArray(child.cell_index(),pya.Trans(1,True,310,-220)))
    source=tmp_path/'source.gds';layout.write(str(source))
    return pya,source,tmp_path/'view.gds',deck


def write(sample):
    _,source,target,deck=sample
    return grid.write_view(source,target,top_cell='TOP',deck_root=deck)


def test_hierarchy_holes_and_labels_preserve_physical_geometry_on_1nm_grid(sample):
    pya,source,target,deck=sample;original=source.read_bytes()
    representation=write(sample)
    assert source.read_bytes()==original
    assert representation['source_dbu_um']==.005
    assert representation['target_dbu_um']==.001
    assert representation['integer_scale']==5
    assert not representation['original_geometry_modified']
    assert not representation['extraction_executed']
    checked=grid.verify_view(source,target,top_cell='TOP',representation=representation,deck_root=deck)
    assert checked['physical_mask_xor_area_target_dbu2']==0 and checked['physical_labels_equal']
    out=pya.Layout();out.read(str(target))
    assert out.dbu==.001 and not out.top_cell().child_instances()
    # GDS represents holes by fractured polygons; assess the physical union.
    region=pya.Region(out.top_cell().begin_shapes_rec(out.layer(8,0))).merged()
    assert sum(p.holes() for p in region.each())==1


def test_deck_1nm_erosion_is_nonzero_on_refined_grid_without_claiming_native_success(sample):
    pya,_,_,_=sample
    representation=write(sample)
    assert representation['physical_qualified'] is False
    coarse_step=round(.001/.005)
    assert coarse_step==0
    original=pya.Region(pya.Box(0,0,100,100))
    assert (original-original.sized(-coarse_step)).is_empty()
    fine=pya.Region(pya.Box(0,0,500,500))
    assert not (fine-fine.sized(-1)).is_empty()


def test_changed_mask_with_same_area_is_not_equivalent(sample):
    pya,source,target,deck=sample;representation=write(sample)
    layout=pya.Layout();layout.read(str(target));top=layout.top_cell()
    index=layout.layer(33,0);region=pya.Region(top.begin_shapes_rec(index))
    layout.clear_layer(index);top.shapes(index).insert(region.transformed(pya.Trans(1,0)))
    layout.write(str(target))
    with pytest.raises(ValueError,match='mask mismatch'):
        grid.verify_view(source,target,top_cell='TOP',representation=representation,deck_root=deck)


@pytest.mark.parametrize('change',['label_position','label_text','fill_hole'])
def test_label_and_hole_corruption_are_not_hidden_by_bbox_or_area(sample,change):
    pya,source,target,deck=sample;representation=write(sample)
    layout=pya.Layout();layout.read(str(target));top=layout.top_cell()
    if change=='fill_hole':
        index=layout.layer(8,0);region=pya.Region(top.begin_shapes_rec(index))
        layout.clear_layer(index)
        for polygon in region.each():top.shapes(index).insert(polygon.bbox())
    else:
        index=layout.layer(8,25);texts=[s.text for s in top.shapes(index).each() if s.is_text()]
        layout.clear_layer(index)
        for text in texts:
            if change=='label_text':text.string='WRONG_TERMINAL'
            else:text.trans=pya.Trans(text.trans.rot,text.x+1,text.y)
            top.shapes(index).insert(text)
    layout.write(str(target))
    with pytest.raises(ValueError):grid.verify_view(source,target,top_cell='TOP',representation=representation,deck_root=deck)


@pytest.mark.parametrize('key,value',[('integer_scale',True),('integer_scale',4),
    ('source_dbu_um',.001),('target_dbu_um',.005),('original_geometry_modified',True)])
def test_stored_representation_cannot_override_actual_grid(sample,key,value):
    _,source,target,deck=sample;representation=write(sample);representation[key]=value
    with pytest.raises(ValueError):grid.verify_view(source,target,top_cell='TOP',representation=representation,deck_root=deck)


def test_original_and_existing_output_are_not_overwritten(sample):
    _,source,target,deck=sample;original=source.read_bytes()
    with pytest.raises(ValueError):grid.write_view(source,source,top_cell='TOP',deck_root=deck)
    write(sample);output=target.read_bytes()
    with pytest.raises(ValueError):write(sample)
    assert source.read_bytes()==original and target.read_bytes()==output


def test_changed_deck_authority_does_not_reuse_stored_acceptance(sample):
    _,source,target,deck=sample;representation=write(sample)
    (deck/'rule_decks/bjt_derivations.lvs').write_text('\n'.join(grid.RULES).replace('-1.nm','-2.nm'),encoding='utf-8')
    with pytest.raises(ValueError,match='authority'):
        grid.verify_view(source,target,top_cell='TOP',representation=representation,deck_root=deck)


def test_fractional_resampling_is_refused_before_output(sample):
    pya,source,target,deck=sample
    layout=pya.Layout();layout.read(str(source));layout.dbu=.0025;layout.write(str(source))
    with pytest.raises(ValueError,match='integer refinement'):write(sample)
    assert not target.exists()


def test_existing_1nm_source_is_identity_grid_conversion(sample):
    pya,source,target,deck=sample
    layout=pya.Layout();layout.read(str(source));layout.dbu=.001;layout.write(str(source))
    representation=write(sample)
    assert representation['integer_scale']==1
    assert grid.verify_view(source,target,top_cell='TOP',representation=representation)['physical_labels_equal']


def test_label_readback_matches_independent_original_physical_coordinates(sample):
    """Distinct signed coordinates expose the former three-argument Trans bug."""
    pya,source,target,deck=sample
    layout=pya.Layout();layout.read(str(source));top=layout.top_cell()
    label=pya.Text('rfnmos',pya.Trans(3,True,123,-79));label.size=14
    top.shapes(layout.layer(63,0)).insert(label);layout.write(str(source))
    representation=write(sample)
    actual=pya.Layout();actual.read(str(target))
    labels=[shape.text for shape in actual.top_cell().shapes(actual.layer(63,0)).each()
            if shape.is_text() and shape.text.string=='rfnmos']
    assert len(labels)==1
    text=labels[0]
    assert (text.x,text.y)==(615,-395)
    assert (text.trans.angle,text.trans.is_mirror(),text.size)==(3,True,70)
    assert representation['original_physical_labels_equal'] is True
    assert grid.verify_view(source,target,top_cell='TOP',representation=representation,
                            deck_root=deck)['original_physical_labels_equal'] is True


def test_original_label_gate_catches_shared_builder_corruption(sample,monkeypatch):
    """Even a shared wrong builder/reference cannot certify moved source labels."""
    pya,source,target,deck=sample
    correct=grid._expected
    def corrupted(*args,**kwargs):
        original,view,counts=correct(*args,**kwargs)
        top=view.top_cell();index=view.layer(8,25)
        texts=[shape.text for shape in top.shapes(index).each() if shape.is_text()]
        view.clear_layer(index)
        for text in texts:
            text.trans=pya.Trans(text.trans.angle,text.trans.is_mirror(),text.y,0)
            top.shapes(index).insert(text)
        return original,view,counts
    monkeypatch.setattr(grid,'_expected',corrupted)
    with pytest.raises(ValueError,match='Original physical label'):
        write(sample)
    # The rejected on-disk artifact also fails the readback entrypoint even if
    # its same corrupted builder is used for recomputation.
    original,_,counts=corrupted(source,'TOP')
    representation=dict(schema=grid.SCHEMA,top_cell='TOP',**counts,
        authority=grid._authority(deck),source_pcell_grid_um=original.dbu,
        original_geometry_modified=False,
        representation='selected_root_flattened_integer_grid_refinement')
    with pytest.raises(ValueError,match='Original physical label'):
        grid.verify_view(source,target,top_cell='TOP',representation=representation,deck_root=deck)


def test_production_fixture_dispatch_stages_original_and_rechecks_real_grid_view(sample,tmp_path,monkeypatch):
    """Synthetic fixture admission; real producer/grid/staged-byte consumers."""
    from metaclaw_core import yaml_io
    from metaclaw_solvers.rfic_array import extraction_request, extraction_profile, extraction_channel_fixtures
    pya,source,_,deck=sample
    folder=tmp_path/'fixture';folder.mkdir()
    original=source.read_bytes();(folder/'layout.gds').write_bytes(original)
    (folder/'reference.cdl').write_text('.SUBCKT TOP\n.ENDS TOP\n',encoding='ascii')
    oracle=extraction_channel_fixtures.frozen_oracle(
        extraction_channel_fixtures.fixture_id('npn13g2_nx10'))
    fixture={'top_cell':'TOP','required_families':['npn13G2']}
    with (folder/'oracle.json').open('w',encoding='utf-8') as stream:
        json.dump(oracle,stream,allow_nan=False)
    with (folder/'fixture.json').open('w',encoding='utf-8') as stream:
        json.dump(fixture,stream,allow_nan=False)
    monkeypatch.setattr(extraction_channel_fixtures,'validate_prepared',lambda path:(fixture,oracle))
    monkeypatch.setattr(extraction_profile,'validate_profile',lambda profile:None)
    profile=dict(schema='SYNTHETIC_PROFILE_NOT_NATIVE',profile_id='synthetic',
                 source_root=str(deck),families={'npn13G2':{}})
    job=tmp_path/'job'
    request=extraction_request.from_fixture(folder/'fixture.json',profile=profile,destination=job)
    assert request['dbu_um']==.001 and request['layout_representation']['integer_scale']==5
    assert request['inputs']['layout']['source_size_bytes']==len(original)
    assert (job/'inputs/source-layout.gds').read_bytes()==original
    assert (folder/'layout.gds').read_bytes()==original
    assert request['rf_dispatch_permitted'] is False and request['authorization_ref'] is None
    extraction_request.validate_staged(request,job)
    # Same-byte-count movement cannot be hidden by the size field or saved PASS.
    out=pya.Layout();out.read(str(job/'inputs/layout.gds'))
    out.top_cell().transform(pya.Trans(1,0));out.write(str(job/'inputs/layout.gds'))
    request['inputs']['layout']['size_bytes']=(job/'inputs/layout.gds').stat().st_size
    yaml_io.write_yaml(job/'request.yaml',request,overwrite=True)
    with pytest.raises(ValueError,match='mismatch|differs'):
        extraction_request.validate_staged(request,job)
