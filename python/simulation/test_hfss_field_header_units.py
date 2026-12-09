"""Explicit native header units must not rescale PtInSI sample coordinates."""
import ast
import math
from pathlib import Path
import re
import textwrap

import pytest


@pytest.fixture(params=['hfss_adapter.py', 'hfss_adapter_v2.py'])
def header_parser(request):
    source = (Path(__file__).parent/'adapters'/request.param).read_text(encoding='utf-8')
    start = source.index('        def _complex_vector_header_triplet(')
    stop = source.index('        def _read_bound_complex_vector_field_export(', start)
    namespace = {'math': math, 'HFSS_COMPLEX_VECTOR_FIELD_HEADER_QUANTITY_RE':
        re.compile(r'^(?P<value>[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?P<unit>[A-Za-z_]+)$')}
    def fail(message):
        raise RuntimeError(message)
    namespace['_complex_vector_field_fail'] = fail
    exec(compile(ast.parse(textwrap.dedent(source[start:stop])), request.param, 'exec'), namespace)
    return namespace['_complex_vector_header_triplet']


@pytest.mark.parametrize('header', ['-1in 2in .5in', '-25.4mm 50.8mm 12.7mm', '-.0254meter .0508meter .0127meter'])
def test_native_lengths_have_same_si_bounds(header_parser, header):
    assert header_parser(header, 'Min') == pytest.approx([-.0254, .0508, .0127], rel=1e-15)


@pytest.mark.parametrize('header', ['0in 1bogus 2in', '0 1 2', '1e999in 0in 0in', '0in 1in'])
def test_unknown_missing_nonfinite_and_wrong_arity_refuse(header_parser, header):
    with pytest.raises(RuntimeError):
        header_parser(header, 'Min')
