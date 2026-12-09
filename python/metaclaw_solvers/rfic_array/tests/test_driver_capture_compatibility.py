"""Historical logical capture and explicit retained-backing receipt boundary."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import process_evidence_export as subject


def legacy():
    return dict(captured_bytes=100,file_count=10,tree_count=4,maximum_bytes=100)


def backed():
    return dict(captured_bytes=125,retained_bytes=100,file_count=10,tree_count=4,maximum_bytes=100)


@pytest.mark.parametrize('value',[
    legacy(),backed(),dict(backed(),retained_bytes=90),
    dict(captured_bytes=652398782,file_count=3511,tree_count=80,maximum_bytes=671088640),
    dict(captured_bytes=682051560,retained_bytes=649916602,file_count=3878,tree_count=90,maximum_bytes=671088640),
],ids=['legacy-at-cap','backed-logical-over-cap','backed-below-cap','historical24-shape','actual25-shape'])
def test_exact_original_and_backed_receipts_remain_unchanged(value):
    before=deepcopy(value)
    assert subject._validate_driver_capture_scope(value) is None
    assert value==before


def test_only_explicit_backing_field_allows_logical_bytes_above_cap():
    value=backed();subject._validate_driver_capture_scope(value)
    value.pop('retained_bytes')
    with pytest.raises(ValueError,match='capture scope'):
        subject._validate_driver_capture_scope(value)


@pytest.mark.parametrize('field',['captured_bytes','retained_bytes','file_count','tree_count','maximum_bytes'])
@pytest.mark.parametrize('value',[0,-1,False,True,1.0,'1',None,float('nan')])
def test_backed_receipt_rejects_nonpositive_or_noninteger_fields_after_baseline(field,value):
    record=backed();subject._validate_driver_capture_scope(record)
    record[field]=value
    with pytest.raises(ValueError,match='capture scope'):
        subject._validate_driver_capture_scope(record)


@pytest.mark.parametrize('field',['captured_bytes','file_count','tree_count','maximum_bytes'])
@pytest.mark.parametrize('value',[0,False,1.0])
def test_historical_receipt_keeps_exact_integer_requirements(field,value):
    record=legacy();subject._validate_driver_capture_scope(record)
    record[field]=value
    with pytest.raises(ValueError,match='capture scope'):
        subject._validate_driver_capture_scope(record)


@pytest.mark.parametrize('bad',['retained_over_cap','retained_over_logical','old_over_cap','extra_old','extra_new',
    'missing_captured','missing_count','missing_tree','missing_max','missing_backing_over_cap','not_mapping'])
def test_closed_shapes_and_each_distinct_byte_bound_are_required(bad):
    record=legacy() if bad in ('old_over_cap','extra_old') else backed()
    subject._validate_driver_capture_scope(record)
    if bad=='retained_over_cap':record['retained_bytes']=101
    elif bad=='retained_over_logical':record.update(captured_bytes=90,retained_bytes=95)
    elif bad=='old_over_cap':record['captured_bytes']=101
    elif bad.startswith('extra_'):record['trusted']=True
    elif bad=='missing_captured':record.pop('captured_bytes')
    elif bad=='missing_count':record.pop('file_count')
    elif bad=='missing_tree':record.pop('tree_count')
    elif bad=='missing_max':record.pop('maximum_bytes')
    elif bad=='missing_backing_over_cap':record.pop('retained_bytes')
    else:record=list(record.items())
    with pytest.raises(ValueError,match='capture scope'):
        subject._validate_driver_capture_scope(record)
