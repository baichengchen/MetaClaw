import json
from pathlib import Path
import pytest
from metaclaw_core.rfic_control.physical import place,read_cell_lef
from metaclaw_core.rfic_control.rtl import generate_rtl


def test_synthesized_core_has_explicit_pad_boundary():
    core=generate_rtl(core_only=True)
    assert "1'bz" not in core
    assert 'assign MISO_DATA=tx_shift[FRAME_BITS-1]' in core
    assert "1'bz" in generate_rtl()


def test_unknown_lef_does_not_produce_empty_physical_success(tmp_path):
    path=tmp_path/'empty.lef';path.write_text('VERSION 5.8 ;')
    with pytest.raises(ValueError,match='No supported'):read_cell_lef(path)


def test_pin_ownership_mirroring_and_def_origin(tmp_path):
    lef=tmp_path/'cells.lef'
    lef.write_text('''MACRO sg13g2_buf_1
 SIZE 0.48 BY 3.78 ;
 PIN A
 DIRECTION INPUT ;
 USE SIGNAL ;
 PORT
 LAYER Metal1 ;
 RECT 0.1 0.2 0.2 0.4 ;
 END
 END A
 PIN X
 DIRECTION OUTPUT ;
 USE SIGNAL ;
 PORT
 LAYER Metal1 ;
 RECT 0.3 0.6 0.4 0.8 ;
 END
 END X
END sg13g2_buf_1
''')
    cells={f'c{i}':{'type':'sg13g2_buf_1','connections':{'A':[i+1],'X':[i+2]}} for i in range(20)}
    mapped=tmp_path/'mapped.json';mapped.write_text(json.dumps({'modules':{'rfic_phase_control':{
        'cells':cells,'ports':{'INPUT':{'direction':'input','bits':[1]},'OUTPUT':{'direction':'output','bits':[21]}}}}}))
    result=place(mapped,lef,tmp_path/'out',design_revision_id='rev_1',architecture='monolithic_on_die')
    fs=next(c for c in result['instances'] if c['orientation']=='FS');x,y=fs['origin_um']
    assert fs['pins']['A']['rectangles'][0]['bounds_um']==[round(x+.1,6),round(y+3.38,6),round(x+.2,6),round(y+3.58,6)]
    assert f'( {round(x*1000)} {round(y*1000)} ) FS' in (tmp_path/'out/control.def').read_text()
    assert result['checks']['single_driver_logic_nets']
    assert not result['physical_qualified'] and result['routing']=='not_implemented'
    assert all(p['physical_terminal'] is None for p in result['ports'])


def _lef_pin_fixture(*, port=' LAYER Metal1 ;\n RECT 0.1 0.2 0.3 0.4 ;', metadata='',
                     size='0.48 BY 3.78', extra_pin='', extra_macro=''):
    return ('MACRO fixture_cell\n SIZE '+size+' ;\n PIN A\n DIRECTION INPUT ;\n USE SIGNAL ;\n'
            +metadata+' PORT\n'+port+'\n END\n END A\n'+extra_pin+'END fixture_cell\n'+extra_macro)


def _read_lef_text(tmp_path,text):
    path=tmp_path/'fixture.lef';path.write_text(text,encoding='utf-8')
    return read_cell_lef(path)


@pytest.mark.parametrize('unsupported',[
    ' POLYGON 0 0 1 0 1 1 ;',
    ' PATH 0 0 1 1 ;',
    ' VIA 0.2 0.3 Via1 ;',
    ' RECT MASK 1 0 0 1 1 ;',
    ' RECT ITERATE 0 0 1 1 DO 2 BY 2 STEP 1 1 ;',
    ' UNRECOGNIZED_GEOMETRY 0 0 1 1 ;',
])
def test_port_unsupported_geometry_cannot_be_silently_dropped(tmp_path,unsupported):
    # A valid rectangle first must not conceal omitted additional geometry.
    text=_lef_pin_fixture(port=' LAYER Metal1 ;\n RECT 0.1 0.2 0.3 0.4 ;\n'+unsupported)
    with pytest.raises(ValueError):_read_lef_text(tmp_path,text)


@pytest.mark.parametrize('bounds',[
    '0.3 0.2 0.1 0.4','0.1 0.4 0.3 0.2','0.1 0.2 0.1 0.4','0.1 0.2 0.3 0.2',
    'NaN 0 1 1','0 0 Inf 1','0 0 1e999 1','0 0 1','0 0 1 1 2',
])
def test_invalid_extra_rect_is_not_ignored_after_valid_pin_shape(tmp_path,bounds):
    text=_lef_pin_fixture(port=' LAYER Metal1 ;\n RECT 0.1 0.2 0.3 0.4 ;\n RECT '+bounds+' ;')
    with pytest.raises(ValueError):_read_lef_text(tmp_path,text)


@pytest.mark.parametrize('size',['0 BY 3.78','0.48 BY 0','-0.48 BY 3.78','NaN BY 3.78','1e999 BY 3.78'])
def test_macro_requires_positive_finite_size(tmp_path,size):
    with pytest.raises(ValueError):_read_lef_text(tmp_path,_lef_pin_fixture(size=size))


def test_pin_geometry_requires_a_port_even_when_layer_and_rect_exist(tmp_path):
    text=_lef_pin_fixture().replace(' PORT\n','').replace('\n END\n END A','\n END A')
    with pytest.raises(ValueError):_read_lef_text(tmp_path,text)


def test_antenna_layer_cannot_supply_missing_port_layer(tmp_path):
    text=_lef_pin_fixture(metadata=' ANTENNAGATEAREA 0.18 LAYER Metal1 ;\n',port=' RECT 0.1 0.2 0.3 0.4 ;')
    with pytest.raises(ValueError):_read_lef_text(tmp_path,text)


def test_layer_does_not_leak_between_distinct_ports(tmp_path):
    text=_lef_pin_fixture(port=' LAYER Metal1 ;\n RECT 0.1 0.2 0.3 0.4 ;\n END\n PORT\n RECT 0.2 0.3 0.4 0.5 ;')
    with pytest.raises(ValueError):_read_lef_text(tmp_path,text)


def test_multiple_ports_keep_each_explicit_layer_and_finite_rectangle(tmp_path):
    text=_lef_pin_fixture(metadata=' ANTENNAMODEL OXIDE1 ;\n ANTENNAGATEAREA 0.18 LAYER Metal5 ;\n',
        port=' LAYER Metal1 ;\n RECT 0.1 0.2 0.3 0.4 ;\n END\n PORT\n LAYER Metal2 ;\n RECT 0.2 0.3 0.4 0.5 ;')
    assert _read_lef_text(tmp_path,text)['fixture_cell']['pins']['A']['rectangles']==[
        {'layer':'Metal1','bounds_um':[.1,.2,.3,.4]}, {'layer':'Metal2','bounds_um':[.2,.3,.4,.5]}]


def test_port_end_and_pin_end_cannot_be_conflated(tmp_path):
    text=_lef_pin_fixture().replace('\n END\n END A','\n END A')
    with pytest.raises(ValueError):_read_lef_text(tmp_path,text)


def test_duplicate_pin_cannot_overwrite_original_geometry(tmp_path):
    duplicate=' PIN A\n DIRECTION INPUT ;\n PORT\n LAYER Metal2 ;\n RECT 0 0 1 1 ;\n END\n END A\n'
    with pytest.raises(ValueError):_read_lef_text(tmp_path,_lef_pin_fixture(extra_pin=duplicate))


def test_duplicate_macro_cannot_overwrite_original_cells(tmp_path):
    with pytest.raises(ValueError):_read_lef_text(tmp_path,_lef_pin_fixture()+_lef_pin_fixture(size='0.96 BY 3.78'))


def test_pin_geometry_outside_port_is_not_added_to_terminal(tmp_path):
    text=_lef_pin_fixture(metadata=' LAYER Metal2 ;\n RECT 2 2 3 3 ;\n')
    with pytest.raises(ValueError):_read_lef_text(tmp_path,text)


def test_empty_second_port_cannot_be_hidden_by_first_port(tmp_path):
    text=_lef_pin_fixture(port=' LAYER Metal1 ;\n RECT 0.1 0.2 0.3 0.4 ;\n END\n PORT\n LAYER Metal2 ;')
    with pytest.raises(ValueError):_read_lef_text(tmp_path,text)


def test_actual_retained_library_and_buffer_port_coordinates_software_only():
    # Optional local authority inspection; no PDK copied into package and no
    # extraction/GDS/kernel/model/timing qualification is inferred from parsing.
    root=Path(__file__).resolve().parents[4]
    path=root/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.ref/sg13g2_stdcell/lef/sg13g2_stdcell.lef'
    if not path.is_file():pytest.skip('Retained local IHP LEF is not part of portable core source')
    cells=read_cell_lef(path)
    assert len(cells)==84
    assert {'sg13g2_dfrbpq_1','sg13g2_tiehi','sg13g2_inv_1','sg13g2_buf_1'}<=set(cells)
    buf=cells['sg13g2_buf_1']
    assert (buf['width_um'],buf['height_um'])==(1.92,3.78)
    expected={'A':[[.285,1.93,.68,2.26]],'X':[[1.3,2.02,1.6,3.18],[1.41,.55,1.6,3.18],[1.31,.55,1.6,1.29]],
        'VDD':[[0,3.56,1.92,4],[.77,2.89,1.03,4]],'VSS':[[0,-.22,1.92,.22],[.765,-.22,1.015,1.07]]}
    assert set(buf['pins'])==set(expected)
    for pin,rects in expected.items():
        assert buf['pins'][pin]['rectangles']==[{'layer':'Metal1','bounds_um':v} for v in rects]
    # Rails legitimately extend outside the nominal site; do not clip them.
    assert buf['pins']['VDD']['rectangles'][0]['bounds_um'][3]>buf['height_um']
    assert buf['pins']['VSS']['rectangles'][0]['bounds_um'][1]<0
