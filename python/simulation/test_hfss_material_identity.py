"""Requested/library/project material names stay bound to exact native identity."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
from simulation.adapters.hfss_construction import material_identity, materials


@pytest.fixture(scope='module')
def backend():
    namespace = {'__name__': '__material_identity_test__', '__file__': __file__}
    exec(compile(render_hfss_pyaedt_script(), '<material-identity-helper>', 'exec'), namespace)
    return SimpleNamespace(**namespace)


class Material:
    def __init__(self, name, owner):
        self.name = name; self.owner = owner; self.updates = 0
        for prop, value in [('permittivity',1.), ('permeability',1.), ('conductivity',0.), ('dielectric_loss_tangent',0.)]:
            setattr(self, prop, SimpleNamespace(value=value))
    def update(self):
        self.updates += 1
        if self.name not in self.owner.roster: self.owner.roster.append(self.name)
        return True


class App:
    def __init__(self, *, library=('air','vacuum','pec'), collision=False, wrong_header=None, wrong_wrapper=None):
        self.roster = ['air', 'Air'] if collision else []
        self.library = {name.casefold(): Material(name, self) for name in library}
        self.entries = {}; self.wrong_header = wrong_header; self.wrong_wrapper = wrong_wrapper
        self.materials = SimpleNamespace(exists_material=self.lookup, add_material=self.add)
        self.odefinition_manager = SimpleNamespace(GetProjectMaterialNames=lambda: list(self.roster))
        self.omaterial_manager = SimpleNamespace(GetData=self.data)
    def lookup(self, name): return self.entries.get(name.casefold(), self.library.get(name.casefold(), False))
    def add(self, name):
        result = Material(self.wrong_wrapper or name, self); self.entries[name.casefold()] = result
        return result
    def data(self, name):
        return [self.wrong_header or 'NAME:'+name, 'conductivity:=', '0']


def source(name, *, library_only=False):
    value = {'id': name}
    if library_only: value['backend_names'] = {'hfss': name}
    else: value['domains'] = {'em': {'conductivity': {'kind':'constant','value':0.,'unit':'S/m'}}}
    return value


@pytest.mark.parametrize('requested,resolved', [('Air','air'), ('Vacuum','vacuum'), ('PEC','pec'), ('CondPLA','CondPLA')])
def test_builtin_and_created_materials_bind_actual_native_name(backend, requested, resolved):
    hfss = App()
    name, record = backend.ensure_material(hfss, source(requested), {})
    assert name == record['native_name'] == resolved
    assert record['requested_native_name'] == requested
    assert record['native_name_binding']['native_definition_header'] == 'NAME:'+resolved
    assert material_identity.verify_binding(record['native_name_binding'], requested, resolved)
    spec = backend.material_definition_spec(source(requested), {})
    materials._verify_definition_record(record, spec)
    again, repeated = backend.ensure_material(hfss, source(requested), {})
    assert again == resolved and repeated['requested_native_name'] == requested


def test_library_only_reference_is_imported_before_exact_project_binding(backend):
    hfss = App(); assert not hfss.roster
    name, record = backend.ensure_material(hfss, source('Air', library_only=True), {})
    assert name == 'air' and hfss.roster == ['air']
    assert record['native_name_binding']['project_material_names'] == ['air']
    assert hfss.library['air'].updates == 1


@pytest.mark.parametrize('options', [{'collision':True}, {'wrong_header':'NAME:Air'}, {'wrong_wrapper':'Unrelated'}])
def test_ambiguous_roster_wrong_native_header_or_wrong_wrapper_refused(backend, options):
    app = App(**options)
    requested = 'CondPLA' if 'wrong_wrapper' in options else 'Air'
    with pytest.raises(RuntimeError): backend.ensure_material(app, source(requested), {})


def test_registry_and_native_resolver_propagate_exact_resolved_identity(backend):
    simir = {'materials':[source('Air')], 'nodes':[], 'parameters':[]}
    context = {}; hfss = App()
    original = deepcopy(simir)
    report = materials.apply(hfss, simir, backend, context)
    assert report['material_registry']['Air']['native_name'] == 'air'
    assert report['material_registry']['Air']['requested_native_name'] == 'Air'
    assert materials.resolve_native_material('Air', simir['materials'][0], context) == 'air'
    assert simir == original
    context['native_material_registry']['Air']['native_name'] = 'Air'
    with pytest.raises(RuntimeError): materials.resolve_native_material('Air', simir['materials'][0], context)


def test_generated_identity_helper_is_exact_same_reviewed_source(backend):
    assert backend._NATIVE_MATERIAL_IDENTITY_SOURCE == Path(material_identity.__file__).read_text(encoding='utf-8')


def test_fresh_reopen_rechecks_namespace_and_exact_header(backend):
    app = App(); _, record = backend.ensure_material(app, source('Air'), {})
    manager = SimpleNamespace(GetProjectMaterialNames=lambda: list(app.roster), GetManager=lambda _: app.omaterial_manager)
    project = SimpleNamespace(GetDefinitionManager=lambda: manager)
    result = material_identity.verify_reopened_identities(project, {'Air': record})
    assert result['verified'] and result['materials']['Air']['resolved_name'] == 'air'
    app.roster.append('AIR')
    with pytest.raises(RuntimeError, match='ambiguous'):
        material_identity.verify_reopened_identities(project, {'Air': record})
    app.roster.pop(); app.wrong_header = 'NAME:Air'
    with pytest.raises(RuntimeError, match='header changed'):
        material_identity.verify_reopened_identities(project, {'Air': record})


def test_wrapper_and_resolved_names_must_agree_exactly(backend):
    app = App(); _, record = backend.ensure_material(app, source('Air'), {})
    proof = deepcopy(record['native_name_binding']); proof['wrapper_name'] = 'Air'
    with pytest.raises(RuntimeError, match='exact native project'):
        material_identity.verify_binding(proof, 'Air', 'air')
