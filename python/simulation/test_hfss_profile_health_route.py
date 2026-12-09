from unittest import mock


def test_hfss_simir_health_uses_registered_profile_without_core_import_probe():
    import app
    from simulation import hfss_profile_discovery
    record = {'engine': 'hfss_simir', 'status': 'discovered', 'available': True,
              'ready_for_execution': False, 'scientific_ready': False,
              'full_payload_verified': False}
    with mock.patch.object(hfss_profile_discovery, 'discover_registered_hfss', return_value=record) as discovery:
        with mock.patch.object(app.subprocess, 'run', side_effect=AssertionError('Core import probe must not run')):
            assert app._probe_engine_health_uncached('hfss_simir') == record
    discovery.assert_called_once_with(app.PROJECT_ROOT)


def test_invalid_registration_cannot_fall_back_to_core_package_detection():
    import app
    from simulation import hfss_profile_discovery
    record = {'engine': 'hfss_simir', 'status': 'invalid_registration', 'available': False,
              'ready_for_execution': False, 'scientific_ready': False}
    with mock.patch.object(hfss_profile_discovery, 'discover_registered_hfss', return_value=record):
        with mock.patch.object(app.subprocess, 'run', side_effect=AssertionError('No fallback')):
            assert app._probe_engine_health_uncached('hfss_simir') == record
