"""Fail-closed native extraction mode semantics; no execution or qualification."""
from copy import deepcopy

SEMANTIC_ROLES = ('body_region','tap_region','cut_contact','hard_conductor',
                  'terminal_annotation','recognition_region','source_mask','UNBOUND','UNBOUND_PROVENANCE')
QUERY_STATUSES = ('OBSERVED','EMPTY_NATIVE_QUERY','UNSUPPORTED_API','LAYER_NOT_PERSISTED',
                  'NO_NET_TERMINAL_REFERENCE','UNCONNECTED_TERMINAL','QUERY_ERROR',
                  'HIERARCHY_QUERY_LIMITATION','LIMIT_EXCEEDED')
STRING_OPTIONS = ('implicit_nets','layout_netlist','run_mode')
BOOL_OPTIONS = ('net_only','no_simplify','combine_devices','purge','purge_nets',
                'purge_devices','disable_tap_extraction','top_lvl_pins',
                'ignore_top_ports_mismatch','no_series_res','no_parallel_res','spice_comments')
CLAIMS = ('device_recognition','net_extraction','geometry_recognition','net_inventory','comparison','body_access','hard_routing','final_channel_comparison')

def mode_from_options(options):
    if options['layout_netlist']:
        return 'diagnostic_script' if options['net_only'] else 'supplied_netlist_comparison'
    return 'layout_extraction_only' if options['net_only'] else 'layout_extraction_comparison'

def validate_mode(record):
    if not isinstance(record,dict) or set(record)!= {'mode','options'}:
        raise ValueError('Exact native mode/options record required')
    options=record['options']
    if not isinstance(options,dict) or set(options)!=set(STRING_OPTIONS+BOOL_OPTIONS):
        raise ValueError('Complete native mode options required')
    if any(type(options[k]) is not bool for k in BOOL_OPTIONS):
        raise ValueError('Native boolean mode options must be actual booleans')
    if any(type(options[k]) is not str for k in STRING_OPTIONS) or options['run_mode'] not in ('flat','deep'):
        raise ValueError('Invalid native string mode options')
    if record['mode']!=mode_from_options(options):
        raise ValueError('Native mode conflicts with observed options')
    return deepcopy(record)

def build_requested(profile, context=None):
    options=profile['strict_options']; typed={}
    for key in BOOL_OPTIONS:
        if options.get(key) not in ('true','false'):raise ValueError('Unknown native boolean option '+key)
        typed[key]=options[key]=='true'
    for key in STRING_OPTIONS:typed[key]=options[key]
    return validate_mode({'mode':mode_from_options(typed),'options':typed})

def evaluate_mode(requested, observed, *, claims=()):
    requested=validate_mode(requested);observed=validate_mode(observed)
    reasons=[];options=observed['options'];claims=tuple(claims)
    if any(c not in CLAIMS for c in claims):reasons.append('UNKNOWN_MODE_CLAIM')
    if requested!=observed:reasons.append('NATIVE_MODE_MISMATCH')
    if any(c in claims for c in ('device_recognition','net_extraction','geometry_recognition','net_inventory','body_access','hard_routing','final_channel_comparison')) and options['layout_netlist']:
        reasons.append('LAYOUT_EXTRACTION_SKIPPED')
    if any(c in claims for c in ('comparison','final_channel_comparison')) and options['net_only']:
        reasons.append('MODE_CHANGED_TO_EXTRACTION_ONLY')
    if 'body_access' in claims and options['disable_tap_extraction']:reasons.append('TAP_RECOGNITION_DISABLED')
    if 'final_channel_comparison' in claims and options['ignore_top_ports_mismatch']:reasons.append('TOP_PORT_MISMATCH_IGNORED')
    if any(c in claims for c in ('hard_routing','body_access','final_channel_comparison')) and options['implicit_nets']:reasons.append('UNREVIEWED_IMPLICIT_NET_POLICY')
    if any(options[k] for k in ('combine_devices','purge','purge_nets','purge_devices')) or any(not options[k] for k in ('no_simplify','no_series_res','no_parallel_res')):
        reasons.append('UNREVIEWED_REDUCTION')
    return {'eligible':not reasons,'reasons':reasons,'physical_qualified':False}
