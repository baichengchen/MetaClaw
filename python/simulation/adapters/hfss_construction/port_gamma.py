"""Geometry-independent pinned native six-mode Gamma acquisition; no solver launch."""
import json, math
from pathlib import Path
GAMMA_SOURCE = ('https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v242/en/'
    'Subsystems/Circuit/Content/HFSS/ComplexPropagationConstant.htm')
GAMMA_SI_STORAGE = 'hfss-v242-Gamma-alpha-Np_per_meter-beta-rad_per_meter/1'
EXPRESSIONS = [f'Gamma({port}:{mode})' for port in ['P1', 'P2'] for mode in [1, 2, 3]]
READER_ID = 'hfss-v242-native-advertised-Gamma-pyaedt101-expression-data/2'


def require(ok,message):
    if not ok:raise ValueError('Native port Gamma: '+message)

def gamma_si(raw_real,raw_imag,raw_unit,*,storage_context):
    """Finite literal/unit parser; default SI is allowed only by exact Gamma API contract."""
    from . import quantities
    require(isinstance(raw_unit,str),'Native Gamma unit metadata missing')
    unit=raw_unit.strip()
    if not unit:
        require(storage_context==GAMMA_SI_STORAGE,'Unitless Gamma needs explicit source-bound SI storage context')
        unit='per_meter'
    require(quantities.parse_quantity('1'+unit,dimension='inverse_length') is not None,
        'Native Gamma unit metadata is not an admitted inverse-length unit')
    components=[]
    for raw in [raw_real,raw_imag]:
        value=quantities.parse_quantity(raw,default_unit=unit,dimension='inverse_length')
        require(value is not None,'Unknown/nonfinite/underflow Gamma literal or unit')
        si=value[0]*value[3]
        require(math.isfinite(si) and (si!=0 or value[0]==0),'Gamma SI conversion overflow/underflow')
        components.append(si)
    return components


def reader_api_preflight():
    """No native calls or checkout: inspect the actual pinned installed API."""
    import inspect
    from importlib.metadata import version
    from ansys.aedt.core.visualization.post.solution_data import SolutionData
    from ansys.aedt.core.visualization.post.common import PostProcessorCommon
    require(version('pyaedt')=='1.0.1','Exact PyAEDT1.0.1 reader implementation required')
    expression=inspect.signature(SolutionData.get_expression_data)
    per_variation=inspect.signature(PostProcessorCommon.get_solution_data_per_variation)
    require(all(k in expression.parameters for k in ['expression','formula','convert_to_SI']),
        'Pinned get_expression_data signature differs')
    require(all(k in per_variation.parameters for k in ['solution_type','setup_sweep_name','context','sweeps','expressions']),
        'Pinned direct per-variation reader signature differs')
    return {'reader_id':READER_ID,'pyaedt':'1.0.1','expression_signature':str(expression),
        'per_variation_signature':str(per_variation),'native_calls':0,'license_checkouts':0,'accepted':True}


def observe(hfss,setup_name,destination):
    from . import quantities
    destination=Path(destination)
    raw_path=destination.with_name(destination.stem+'-raw.json')
    report_module=hfss.odesign.GetModule('ReportSetup')
    contexts=[];discovery=[]
    found=[]
    for category in ['Modal Solution Data','Fields']:
        record={'category':category,'contexts':[],'quantities':[]}
        try:
            actual=list(report_module.GetAvailableSolutions(category))
            require(len(actual)<=64 and all(isinstance(v,str) and v for v in actual),'Bounded actual native context roster required')
            record['contexts']=actual
            for solution in actual:
                if str(solution).split(':',1)[0].strip()!=setup_name:continue
                available=list(hfss.post.available_report_quantities(report_category=category,solution=solution,quantities_category='Gamma'))
                record['quantities'].append({'solution':solution,'Gamma':available})
                contexts.append(solution)
                if set(available)==set(EXPRESSIONS) and len(available)==6:found.append((category,solution,available))
        except Exception as error:record['error']=type(error).__name__+': '+str(error)
        discovery.append(record)
    discovery_path=destination.with_name(destination.stem+'-contexts.json')
    with discovery_path.open('x',encoding='utf-8') as f:f.write(json.dumps({'reader_id':READER_ID,'native_ReportSetup_discovery':discovery,
        'no_cached_default_adaptive_context_used':True},indent=2,allow_nan=False))
    # Prefer the declared propagation-constant report when both native report
    # categories advertise the identical six quantities; never invent a context.
    modal=[entry for entry in found if entry[0]=='Modal Solution Data']
    if modal:found=modal
    require(len(found)==1,'Exactly one actually solved context with six Gamma quantities required')
    category,solution,available=found[0]
    # This pinned API calls GetSolutionDataPerVariation directly. The higher
    # convenience reader rejects PortOnly using a synthetic default-adaptive list.
    result=hfss.post.get_solution_data_per_variation(solution_type=category,setup_sweep_name=solution,
        context=[],sweeps={'Freq':['14.01GHz']},expressions=EXPRESSIONS)
    require(result is not None and result.primary_sweep=='Freq' and len(result.expressions)==6
        and set(result.expressions)==set(EXPRESSIONS),'Native exact Gamma data unavailable')
    frequencies=list(result.primary_sweep_values)
    unit=result.units_sweeps.get('Freq')
    raw=[]
    for expression in EXPRESSIONS:
        xr,real=result.get_expression_data(expression,formula='real',convert_to_SI=False)
        xi,imag=result.get_expression_data(expression,formula='imag',convert_to_SI=False)
        xr=list(xr);xi=list(xi);real=list(real);imag=list(imag)
        raw_unit=result.units_data.get(expression)
        raw.append({'expression':expression,'real':real,'imaginary':imag,'real_frequency_values':xr,
            'imag_frequency_values':xi,'unit':raw_unit})
    # Preserve native literals/units before any SI or physical admission gate.
    # Nonfinite Python values are represented by their literal string in this
    # diagnostic artifact; they are never admitted into the typed spectrum.
    def diagnostic(value):
        if isinstance(value,float) and not math.isfinite(value):return str(value)
        if isinstance(value,list):return [diagnostic(v) for v in value]
        if isinstance(value,dict):return {k:diagnostic(v) for k,v in value.items()}
        return value
    with raw_path.open('x',encoding='utf-8') as f:f.write(json.dumps(diagnostic({'solved_contexts':contexts,'solution':solution,
        'available_Gamma':available,'frequency_values':frequencies,'frequency_unit':unit,'native':raw,
        'storage_context':GAMMA_SI_STORAGE,'primary_SI_definition':GAMMA_SOURCE,'reader_id':READER_ID,
        'native_report_category':category}),indent=2,allow_nan=False))
    require(len(frequencies)==1 and isinstance(unit,str) and quantities.quantities_equal('14.01GHz',str(frequencies[0])+unit,
        dimension='frequency',allow_unit_conversion=True),'Actual Gamma frequency differs')
    rows=[]
    for item in raw:
        expression=item['expression'];real=item['real'];imag=item['imaginary']
        require(len(real)==len(imag)==1,'One native complex Gamma per mode required')
        require(len(item['real_frequency_values'])==len(item['imag_frequency_values'])==1
            and quantities.numeric_equal(frequencies[0],item['real_frequency_values'][0])
            and quantities.numeric_equal(frequencies[0],item['imag_frequency_values'][0]),
            'Actual real/imaginary frequency axes differ')
        alpha,beta=gamma_si(real[0],imag[0],item['unit'],storage_context=GAMMA_SI_STORAGE)
        port,mode=expression[6:-1].split(':')
        rows.append({'port':port,'mode':int(mode),'native_expression':expression,'alpha_per_m':alpha,'beta_rad_per_m':beta})
    return {'frequency_hz':14.01e9,'modes':rows,'raw_path':str(raw_path),
        'native_files':[str(raw_path),str(discovery_path)],'unit_context':'alpha:Np/m;beta:rad/m;time:+jwt'}
