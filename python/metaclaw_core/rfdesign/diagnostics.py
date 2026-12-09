"""Read-only native network diagnostics, separate from qualified evaluations.

This first adapter admits only unconverged educational on-die aperture records.
Exact source-project binding prevents a diagnostic from being attached to a newer
process candidate merely because its design ID is unchanged. Validation establishes
record consistency, not simulator authenticity or scientific validity.
"""
from .records import RfDesignError, closed, finite_number, identifier, same

SCHEMA = 'metahz.rfdesign-native-network-diagnostic/v1'
MAX_REPORTS = 8
MAX_FREQUENCIES = 64


def validate_native_diagnostics(reports, project, physical):
    if not isinstance(reports, list) or len(reports) > MAX_REPORTS:
        raise RfDesignError('INVALID_NATIVE_DIAGNOSTIC', 'at most eight diagnostic records are supported')
    seen = set()
    for index, record in enumerate(reports):
        path = f'native_diagnostics[{index}]'
        closed(record, path, ('schema', 'id', 'source_project', 'port_ids', 'frequencies_hz',
                             's_ri', 'reference_impedance_ohm', 'convergence', 'scope',
                             'physical_rf_evidence', 'scientific_qualified', 'source_refs',
                             'limitations', 'wave_definition', 'phasor', 'matrix_axes'))
        identifier(record['id'], path + '.id')
        if record['id'] in seen:
            raise RfDesignError('DUPLICATE_ID', 'diagnostic IDs must be unique', path)
        seen.add(record['id'])
        if (record['schema'] != SCHEMA or record['scope'] != 'educational_passive_aperture_only'
                or record['physical_rf_evidence'] is not False
                or record['scientific_qualified'] is not False):
            raise RfDesignError('UNSUPPORTED_EVIDENCE', 'only unqualified educational aperture diagnostics are admitted', path)
        if project['architecture'] != 'monolithic_on_die' or not same(record['source_project'], project):
            raise RfDesignError('NATIVE_DIAGNOSTIC_BINDING_MISMATCH', 'diagnostic requires its exact original on-die project', path)
        expected_ports = [f'port_ant_ch_{i:02d}' for i in range(16)]
        actual_ports = {p['id'] for p in physical['port_map']['ports']}
        if record['port_ids'] != expected_ports or not set(expected_ports) <= actual_ports:
            raise RfDesignError('PORT_BINDING_MISMATCH', 'sixteen ports must retain canonical outgoing/incident order', path)
        if (record['wave_definition'] != 'rms_real_reference_power'
                or record['phasor'] != 'exp_positive_jwt'
                or record['matrix_axes'] != ['frequency', 'outgoing_port', 'incident_port']):
            raise RfDesignError('NORMALIZATION_MISMATCH', 'explicit canonical wave and matrix-axis conventions required', path)
        refs = record['reference_impedance_ohm']
        if not isinstance(refs, list) or len(refs) != 16:
            raise RfDesignError('PORT_BINDING_MISMATCH', 'one real reference impedance per port required', path)
        if any(finite_number(v, path + '.reference_impedance_ohm') <= 0 for v in refs):
            raise RfDesignError('OUT_OF_DOMAIN', 'reference impedances must be positive', path)
        ports_by_id = {p['id']: p for p in physical['port_map']['ports']}
        if refs != [ports_by_id[port]['reference_impedance_ohm'] for port in expected_ports]:
            raise RfDesignError('NORMALIZATION_MISMATCH', 'diagnostic reference impedances differ from the canonical port map', path)
        frequencies = record['frequencies_hz']
        if not isinstance(frequencies, list) or not 1 <= len(frequencies) <= MAX_FREQUENCIES:
            raise RfDesignError('INVALID_NATIVE_DIAGNOSTIC', 'one to 64 diagnostic frequency samples required', path)
        previous = 0
        for frequency in frequencies:
            value = finite_number(frequency, path + '.frequencies_hz')
            if value <= previous:
                raise RfDesignError('OUT_OF_DOMAIN', 'positive strictly increasing frequencies required', path)
            previous = value
        matrices = record['s_ri']
        if not isinstance(matrices, list) or len(matrices) != len(frequencies):
            raise RfDesignError('DATASET_SHAPE_MISMATCH', 'one S matrix per frequency required', path)
        for matrix in matrices:
            if not isinstance(matrix, list) or len(matrix) != 16:
                raise RfDesignError('DATASET_SHAPE_MISMATCH', 'S requires sixteen outgoing ports', path)
            for row in matrix:
                if not isinstance(row, list) or len(row) != 16:
                    raise RfDesignError('DATASET_SHAPE_MISMATCH', 'S requires sixteen incident ports', path)
                for entry in row:
                    closed(entry, path + '.s_ri', ('re', 'im'))
                    finite_number(entry['re'], path + '.s_ri.re')
                    finite_number(entry['im'], path + '.s_ri.im')
        convergence = closed(record['convergence'], path + '.convergence',
                             ('accepted', 'final_delta_s', 'criterion', 'passes'))
        if convergence['accepted'] is not False:
            raise RfDesignError('UNSUPPORTED_EVIDENCE', 'converged native admission requires the qualified adapter', path)
        if (finite_number(convergence['final_delta_s'], path + '.convergence.final_delta_s') < 0
                or not 0 < finite_number(convergence['criterion'], path + '.convergence.criterion') < 1
                or type(convergence['passes']) is not int or not 1 <= convergence['passes'] <= 10000):
            raise RfDesignError('INVALID_NATIVE_DIAGNOSTIC', 'invalid convergence diagnostic', path)
        for key in ('source_refs', 'limitations'):
            values = record[key]
            if (not isinstance(values, list) or not 1 <= len(values) <= 32
                    or any(not isinstance(v, str) or not 1 <= len(v) <= 2048 for v in values)):
                raise RfDesignError('INVALID_NATIVE_DIAGNOSTIC', 'bounded source references and limitations required', path + '.' + key)
    return reports
