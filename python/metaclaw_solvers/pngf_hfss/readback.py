"""Compare native AEDT readback/SaveAs with admitted export geometry; no solver."""
from __future__ import annotations

from datetime import datetime, timezone
import math
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scalar(value, unit=''):
    require(not isinstance(value, bool), 'Boolean is not a physical scalar')
    if isinstance(value, (int, float)):
        result = float(value)
    else:
        match = re.fullmatch(r'\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zµ]*)\s*', str(value))
        require(match is not None, f'Unrecognized scalar {value!r}')
        number, suffix = match.groups()
        scales = {'': {'': 1}, 'Hz': {'': 1, 'Hz': 1, 'kHz': 1e3, 'MHz': 1e6, 'GHz': 1e9},
                  'mm': {'': 1, 'mm': 1, 'm': 1000, 'cm': 10, 'um': .001, 'µm': .001},
                  'deg': {'': 1, 'deg': 1}, 'ohm': {'': 1, 'ohm': 1}}
        require(suffix in scales[unit], f'Unexpected unit {suffix!r} for {unit}')
        result = float(number) * scales[unit][suffix]
    require(math.isfinite(result), 'Nonfinite physical scalar')
    return result


def close(actual, expected, message, unit=''):
    require(math.isclose(scalar(actual, unit), float(expected), rel_tol=1e-11, abs_tol=1e-9), message)


def vector(actual, expected, message):
    require(isinstance(actual, list) and len(actual) == len(expected), message + ': dimension')
    for actual_value, expected_value in zip(actual, expected):
        close(actual_value, expected_value, message)


def unique(rows, key, value):
    matches = [row for row in rows if row.get(key) == value]
    require(len(matches) == 1, f'Expected exactly one {key}={value}, found {len(matches)}')
    return matches[0]


def named(tree, name):
    found = []
    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == name:
                    found.append(item)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    visit(tree)
    require(len(found) == 1 and isinstance(found[0], dict), f'Missing or ambiguous native {name}')
    return found[0]


def verify(readback, model, adaptive_policy):
    checks = []
    summary = {'source': model.get('source'), 'scope': 'native unsolved geometry/setup and separate SaveAs readback; no RF validation'}
    def check(name, function):
        try:
            details = function()
            checks.append({'name': name, 'passed': True, **({'details': details} if details is not None else {})})
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            checks.append({'name': name, 'passed': False, 'error': str(error)})

    def lifecycle():
        require(model['schema'] == 'metahz.antenna.hfss-export-model/1' and model['state'] == 'unsolved_comparison_input', 'Wrong export model')
        require(readback['schema'] == 'metaclaw.pngf-aedt-native-readback/1', 'Wrong readback schema')
        require(readback['errors'] == [], 'Native inspector did not pass')
        require(readback['sourceBytesUnchanged'] is True, 'Exported source modified')
        require(readback['ownedDesktop']['verified'] is True, 'Native Desktop ownership unverified')
        require(str(readback['ownedDesktop']['version']).startswith('2024.2'), 'Wrong native AEDT release')
        require(readback['units'] == model['units'] == 'mm' and readback['solutionType'] == 'Modal', 'Wrong units or solution type')
        require(readback['nativeValidationReturn'] == 1 and readback['nativeMessages'] == [], 'Native validation/errors gate failed')
        require(readback['nativeReportNames'] == [], 'Unexpected inherited reports')
    check('native_identity_and_input_scope', lifecycle)

    objects = readback.get('objects', [])
    expected_copper = [(f"{'Ground' if rectangle['net'] == model['port']['referenceNet'] else 'Radiator'}_{index + 1:04d}", rectangle)
                       for index, rectangle in enumerate(model['copper']['rectangles'])]
    def geometry():
        expected_names = {'Substrate', 'FeedSheet', 'AirBox', *(name for name, _ in expected_copper)}
        require(len(objects) == len(expected_names) and {obj['name'] for obj in objects} == expected_names, 'Native object inventory differs')
        for name, rectangle in expected_copper:
            obj = unique(objects, 'name', name)
            x, y, z = rectangle['originMm']; width, height = rectangle['sizeMm']
            require(obj['type'] == 'Sheet', name + ': copper is not a sheet')
            vector(obj['boundingBox'], [x, y, z, x + width, y + height, z], name + ': bounding box')
            require(len(obj['faceAreas']) == 1, name + ': wrong face count')
            close(obj['faceAreas'][0], width * height, name + ': area')
        total = sum(unique(objects, 'name', name)['faceAreas'][0] for name, _ in expected_copper)
        summary.update(copperRectangleCount=len(expected_copper), copperAreaMm2=total)
        return {'rectangles': len(expected_copper), 'totalAreaMm2': total}
    check('exact_copper_geometry', geometry)

    def substrate_material():
        obj = unique(objects, 'name', 'Substrate'); origin, size = model['board']['originMm'], model['board']['sizeMm']
        require(obj['type'] == 'Solid' and obj['solveInside'] is True, 'Substrate must be a solved dielectric solid')
        vector(obj['boundingBox'], origin + [origin[i] + size[i] for i in range(3)], 'Substrate bounding box')
        material_name = obj['material'].casefold()
        matches = [props for name, props in readback['materials'].items() if name.casefold() == material_name]
        require(len(matches) == 1, 'Assigned substrate material is absent or ambiguous')
        props = matches[0]
        close(props['permittivity'], model['board']['material']['relativePermittivity'], 'Substrate permittivity')
        close(props['dielectric_loss_tangent'], model['board']['material']['lossTangent'], 'Substrate loss tangent')
        close(props['permeability'], 1, 'Substrate permeability'); close(props['conductivity'], 0, 'Substrate conductivity')
    check('substrate_and_assigned_material', substrate_material)

    def air_geometry():
        obj = unique(objects, 'name', 'AirBox'); padding = 299792458000 / min(model['frequenciesHz']) / 4
        origin, size = model['board']['originMm'], model['board']['sizeMm']
        require(obj['type'] == 'Solid' and obj['solveInside'] is True and obj['material'].casefold() == 'vacuum', 'Wrong air region material/type')
        vector(obj['boundingBox'], [value - padding for value in origin] + [origin[i] + size[i] + padding for i in range(3)], 'Quarter-wavelength air box')
        summary['airPaddingMm'] = padding
    check('open_region_geometry', air_geometry)

    def feed_geometry():
        obj = unique(objects, 'name', 'FeedSheet'); x, y, z = model['port']['originMm']; width, height = model['port']['sizeMm']
        require(obj['type'] == 'Sheet' and len(obj['faceAreas']) == 1, 'Feed is not a single sheet')
        vector(obj['boundingBox'], [x, y, z, x + width, y + height, z], 'Feed sheet bounding box')
        close(obj['faceAreas'][0], width * height, 'Feed area')
    check('feed_sheet_geometry', feed_geometry)

    def feed_settings(boundaries):
        feed = boundaries['Feed']
        require(feed['BoundType'] == 'Lumped Port' and feed['LumpedPortType'] == 'Modal', 'Wrong native feed boundary kind')
        require(feed['DoDeembed'] is False, 'Unexpected port deembedding')
        close(feed['Impedance'], model['port']['referenceOhm'], 'Port impedance', 'ohm')
        mode = feed['Modes']['Mode1']; require(mode['UseIntLine'] is True and mode['ModeNum'] == 1, 'Missing driven-mode integration line')
        close(mode['RenormImp'], model['port']['referenceOhm'], 'Port renormalization', 'ohm')
        positions = mode['IntLine']['GeometryPosition']; require(len(positions) == 2, 'Wrong integration-line endpoints')
        for position, point in zip(positions, [model['port']['integrationLineMm'][key] for key in ('start', 'end')]):
            require(position['IsAttachedToEntity'] is True and position['hasXYZ'] is True, 'Port endpoint is not bound to native geometry')
            for name, expected in zip(('XPosition', 'YPosition', 'ZPosition'), point):
                close(position[name], expected, 'Integration-line coordinate ' + name, 'mm')

    def boundaries():
        entries = readback['boundaries']; require({row['name'] for row in entries} == {'Copper_PEC', 'OpenBoundary', 'Feed'} and len(entries) == 3, 'Unexpected boundary inventory')
        by_name = {row['name']: row['props'] for row in entries}
        feed_settings(by_name)
        require(by_name['Copper_PEC']['BoundType'] == 'Perfect E' and by_name['Copper_PEC']['InfGroundPlane'] is False, 'Copper boundary is not finite PEC')
        require(by_name['OpenBoundary']['BoundType'] == 'Radiation' and by_name['OpenBoundary']['IsForPML'] is False, 'Wrong radiation boundary')
        copper_ids = {unique(objects, 'name', name)['id'] for name, _ in expected_copper}
        require(set(by_name['Copper_PEC']['Objects']) == copper_ids, 'PEC object assignment differs from copper')
        require(set(by_name['OpenBoundary']['Objects']) == {unique(objects, 'name', 'AirBox')['id']}, 'Open boundary has wrong object')
        def faces(name):
            obj = unique(objects, 'name', name); ids = obj.get('faceIds', obj.get('faceIDs'))
            require(isinstance(ids, list) and len(ids) == len(obj['faceAreas']) and len(set(ids)) == len(ids), name + ': missing/duplicate native face IDs')
            return {int(value) for value in ids}
        all_faces = [int(face) for obj in objects for face in obj.get('faceIds', obj.get('faceIDs', []))]
        require(len(all_faces) == len(set(all_faces)), 'Face identity is ambiguous across objects')
        expected = {'Copper_PEC': set().union(*(faces(name) for name, _ in expected_copper)), 'OpenBoundary': faces('AirBox'), 'Feed': faces('FeedSheet')}
        require(len(expected['OpenBoundary']) == 6 and len(expected['Feed']) == 1, 'Wrong boundary face counts')
        assignments = readback['nativeBoundaryAssignments']
        for name, expected_faces in expected.items():
            actual = [int(value) for value in assignments[name]]
            require(len(actual) == len(set(actual)) and set(actual) == expected_faces, name + ': native assignment does not match object faces')
        require(set(by_name['Feed']['Faces']) == expected['Feed'], 'Parsed feed and native face assignment disagree')
        require(readback['excitations'] == ['Feed:1'], 'Unexpected/missing native port excitation')
        excitation = readback['nativeTrees']['Excitations']['children']['Feed']['props']
        require(excitation['Type'] == 'Lumped Port' and excitation['Deembed'] is False and excitation['Renorm All Modes'] is True, 'Native excitation mode/deembedding/renormalization differs')
        close(excitation['Num Modes'], 1, 'Native excitation mode count')
        close(excitation['Impedance'], model['port']['referenceOhm'], 'Native excitation impedance', 'ohm')
        close(excitation['Renorm Imped'], model['port']['referenceOhm'], 'Native excitation renormalization impedance', 'ohm')
        return {name: len(ids) for name, ids in expected.items()}
    check('feed_and_native_boundary_face_assignments', boundaries)

    def setup_settings(props):
        require(props['SetupType'] == 'HfssDriven' and props['SolveType'] == 'Single' and props['IsEnabled'] is True, 'Wrong adaptive setup type/state')
        close(props['Frequency'], max(model['frequenciesHz']), 'Adaptive frequency', 'Hz')
        for key, expected in adaptive_policy.items():
            close(props[key], expected, 'Adaptive ' + key)
        require(props['MeshLink']['ImportMesh'] is False and props['SaveAnyFields'] is True and props['SaveRadFieldsOnly'] is False, 'Wrong mesh/field preservation')
        sweep = props['Sweeps']['PNGF_Samples']
        require(sweep['Type'] == 'Discrete' and sweep['IsEnabled'] is True and sweep['SaveFields'] is True and sweep['SaveRadFields'] is True, 'Discrete sweep/field flags changed')
        ranges = sweep['SweepRanges']['Subrange']; ranges = ranges if isinstance(ranges, list) else [ranges]
        actual = []
        for item in [sweep] + ranges:
            require(item['RangeType'] == 'SinglePoints' and item['SaveSingleField'] is True, 'Missing explicit single-point field sample')
            start, end = scalar(item['RangeStart'], 'Hz'), scalar(item['RangeEnd'], 'Hz')
            require(start == end, 'Sweep introduces an unrequested interval')
            actual.append(start)
        require(actual == model['frequenciesHz'], 'Discrete sweep differs from exact selected frequencies')
        require(all(hz in actual for hz in model['targetFrequenciesHz']), 'Target field sample omitted')
        return {'sampleCount': len(actual), 'adaptiveFrequencyHz': max(actual)}

    def setup():
        require(readback['nativeSetupNames'] == ['HFSS_Verification'] and readback['nativeSweepNames'] == {'HFSS_Verification': ['PNGF_Samples']}, 'Native setup/sweep inventory changed')
        details = setup_settings(unique(readback['setups'], 'name', 'HFSS_Verification')['props'])
        native = readback['nativeTrees']['Analysis']['children']['HFSS_Verification']
        require(native['children']['PNGF_Samples']['props']['Type'] == 'Discrete', 'Native OO sweep is not discrete')
        close(native['props']['Solution Freq'], max(model['frequenciesHz']), 'Native OO adaptive frequency', 'Hz')
        return details
    check('adaptive_setup_and_exact_discrete_fields', setup)

    def sphere():
        require(len(readback['fieldSetups']) == 1, 'Unexpected field setup inventory')
        props = unique(readback['fieldSetups'], 'name', 'RadiationPattern')['props']
        require(props['Type'] == 'Infinite Sphere' and props['CSDefinition'] == 'Theta-Phi' and props['UseLocalCS'] is False and props['UseCustomRadiationSurface'] is False, 'Wrong sphere frame/type/surface')
        for key, expected in [('ThetaStart', 0), ('ThetaStop', 180), ('ThetaStep', 5), ('PhiStart', 0), ('PhiStop', 360), ('PhiStep', 5)]:
            close(props[key], expected, key, 'deg')
        native = readback['nativeTrees']['Radiation']['children']['RadiationPattern']['props']
        require(native['Type'] == 'Infinite Sphere' and native['Coordinate System'] == 'Global' and native['CS Definition'] == 'Theta-Phi', 'Native sphere properties differ')
        for key, expected in [('Start Theta', 0), ('Stop Theta', 180), ('Theta step', 5), ('Start Phi', 0), ('Stop Phi', 360), ('Phi Step', 5)]:
            close(native[key], expected, key, 'deg')
    check('native_full_sphere', sphere)

    def mesh():
        native = readback['nativeTrees']['Mesh']['children']['CopperAndFeedMesh']['props']
        require(native['Type'] == 'Length Based' and native['Enabled'] is True and native['Region'] == 'On Selection' and native['Restrict Length'] is True and native['Restrict Max Elems'] is False, 'Surface mesh policy differs')
        length = min([dimension for _, rectangle in expected_copper for dimension in rectangle['sizeMm']] + model['port']['sizeMm']) / 2
        close(native['Max Length'], length, 'Native surface mesh length', 'mm')
    check('native_surface_mesh_settings', mesh)

    def roundtrip():
        require(readback['savePerformed'] is True and 'Separate native-saved.aedt' in readback['saveScope'], 'Separate native SaveAs evidence missing')
        details = setup_settings(named(readback['nativeSavedAnalysis'], 'HFSS_Verification'))
        saved = named(readback['nativeSavedBoundaries']['BoundarySetup'], 'Boundaries')
        feed_settings(saved)
        require(saved['Copper_PEC']['BoundType'] == 'Perfect E' and saved['Copper_PEC']['InfGroundPlane'] is False and saved['OpenBoundary']['BoundType'] == 'Radiation', 'Native SaveAs altered boundaries')
        for name, field in [('Copper_PEC', 'Objects'), ('OpenBoundary', 'Objects'), ('Feed', 'Faces')]:
            original = unique(readback['boundaries'], 'name', name)['props'][field]
            require(saved[name][field] == original, 'Native SaveAs changed ' + name + ' assignments')
        return details
    check('native_saveas_preserves_exact_sweep_and_feed', roundtrip)

    return {'schema': 'metaclaw.pngf-aedt-semantic-verification/1', 'checkedAt': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            'passed': all(item['passed'] for item in checks), 'checks': checks, 'summary': summary,
            'scientificValidation': False}
