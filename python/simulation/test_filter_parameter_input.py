"""Execute the shipped controller's request selection, including retained text."""
from test_filter_planar_ui import run_ui


def test_numeric_edits_are_submitted_despite_prefilled_description(tmp_path):
    run_ui(tmp_path, {}, r"""
const ui=create(()=>Promise.resolve(response({success:false,error:'end at request'})));
const oldText=ui.field('specText').value;
ui.input('f0Ghz','3.5');ui.input('bwMhz','300');ui.input('rlDb','25');
action(ui,'design');await settle();
assert.equal(ui.field('specText').value,oldText);
assert.deepEqual(ui.requests[0].body,{spec:{f0_hz:3.5e9,bw_hz:3e8,order:4,
 return_loss_db:25,tx_zeros:[1.8,-1.8],topology:'folded',technology:'microstrip_open_loop'}});
ui.input('specText','four pole at 1 GHz');action(ui,'design');await settle();
assert.deepEqual(ui.requests[1].body,{text:'four pole at 1 GHz'});
""")
