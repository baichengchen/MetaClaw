"""Versioned Ruby observation hook fragment. Never reads a saved native DB."""
import json
import re
from collections import Counter


def name_source_layers(profile):
    """Persist names on the actual reviewed DRC layer objects before extraction.

    KLayout's name(layer, name[, layer, datatype]) registers geometry for later
    L2N queries; it adds no connection. Ambiguous source assignments remain
    unbound. This uses variable identifiers, never evaluates a rule expression.
    """
    declarations = profile['layer_declarations']
    counts = Counter(row['symbol'] for row in declarations)
    lines = ['# Retain source layer names; no connect/global/implicit operation.']
    for row in declarations:
        symbol = row['symbol']
        if not re.fullmatch(r'[a-z][A-Za-z0-9_]*', symbol):
            raise ValueError('Invalid captured native layer variable')
        if counts[symbol] != 1:
            continue
        original = row['original_gds']
        extra = '' if original is None else ', %d, %d' % (original['layer'], original['datatype'])
        lines.append(f'if defined?({symbol}) && {symbol}.respond_to?(:data)')
        lines.append(f"  name({symbol}, '{symbol}'{extra})")
        lines.append('end')
    return '\n'.join(lines)+'\n'

def literal(value):
    encoded=json.dumps(value,separators=(',',':'),ensure_ascii=True)
    return "'"+encoded.replace('\\','\\\\').replace("'","\\'")+"'"

def setup(request,profile):
    return r'''
requested_mode = JSON.parse(%s)
source_layers = JSON.parse(%s)
parent_obligations = JSON.parse(%s)
database_id = raw_identity['attempt_id'] + '.native'
observed_options = {'net_only'=>NET_ONLY,'no_simplify'=>!SIMPLIFY,
 'combine_devices'=>COMBINE_DEVICES,'purge'=>PURGE,'purge_nets'=>PURGE_NETS,
 'purge_devices'=>PURGE_DEVICES,'implicit_nets'=>IMPLICIT_NETS,
 'disable_tap_extraction'=>DISABLE_TAP_EXTRACTION,'top_lvl_pins'=>TOP_LVL_PINS,
 'ignore_top_ports_mismatch'=>!!IGNORE_TOP_PORTS_MISMATCH,'no_series_res'=>!SERIES_RES,
 'no_parallel_res'=>!PARALLEL_RES,'run_mode'=>($run_mode == 'deep' ? 'deep' : 'flat'),
 'layout_netlist'=>LAYOUT_NETLIST_PATH,'spice_comments'=>SPICE_WITH_COMMENTS}
observed_mode = LAYOUT_NETLIST ? (NET_ONLY ? 'diagnostic_script' : 'supplied_netlist_comparison') : (NET_ONLY ? 'layout_extraction_only' : 'layout_extraction_comparison')
mode_observation = {'requested'=>requested_mode,'observed'=>{'mode'=>observed_mode,'options'=>observed_options},
 'provenance'=>{'entry'=>'sg13g2.lvs','source_locators'=>['sg13g2.lvs:SWITCHES']},'capture'=>'native_deck_constants'}
native_l2n = respond_to?(:l2n_data, true) ? l2n_data : nil
raw_layers = []; raw_regions = []; raw_queries = []; native_layers = {}
frame = 'NATIVE_NET_CIRCUIT_LOCAL'
if native_l2n && native_l2n.respond_to?(:layer_indexes)
  native_l2n.layer_indexes.each do |index|
    name = native_l2n.layer_name(index)
    info = native_l2n.layer_info(index)
    original = (info && info.layer >= 0 && info.datatype >= 0) ? {'layer'=>info.layer,'datatype'=>info.datatype} : nil
    named = source_layers.select { |row| row['symbol'] == name && !name.to_s.empty? }
    candidates = named.empty? ? source_layers.select { |row| original && row['original_gds'] == original } : named
    candidates = candidates.select { |row| row['original_gds'].nil? || row['original_gds'] == original }
    declaration = candidates.size == 1 ? candidates.first : nil
    row = {'id'=>"layer.#{index}",'database_id'=>database_id,'native_layer_index'=>index,
      'native_layer_name'=>name.to_s.empty? ? nil : name,'symbol'=>declaration ? declaration['symbol'] : "native_index_#{index}",
      'original_gds'=>original,'derived_expression'=>declaration ? declaration['derived_expression'] : 'UNBOUND_NATIVE_LAYER',
      'semantic_role'=>declaration ? declaration['semantic_role'] : 'UNBOUND_PROVENANCE',
      'source_locator'=>declaration ? declaration['source_locator'] : {'path'=>nil,'line'=>nil},
      'persistence'=>'PERSISTED','coordinate_frame'=>frame,'dbu_um'=>dbu}
    raw_layers << row; native_layers[index] = row
  end
end
source_layers.each_with_index do |declaration, ordinal|
  next if raw_layers.any? { |row| row['symbol'] == declaration['symbol'] && row['source_locator'] == declaration['source_locator'] }
  raw_layers << declaration.merge({'id'=>"source_layer.#{ordinal}",'database_id'=>database_id,
    'native_layer_index'=>nil,'native_layer_name'=>nil,'persistence'=>native_l2n ? 'LAYER_NOT_PERSISTED' : 'UNSUPPORTED_API',
    'coordinate_frame'=>frame,'dbu_um'=>dbu})
end
polygon_count = 0; vertex_count = 0
''' % (literal(request['native_policy']),literal(profile['layer_declarations']),literal(request['context']['parent_obligations']))

TERMINAL_QUERY=r'''
      query = {'id'=>"#{circuit_id}.d#{device.id}.t#{terminal.id}",'device_id'=>"#{circuit_id}.d#{device.id}",
        'terminal_role'=>terminal.name,'net_id'=>net.nil? ? nil : "#{circuit_id}.n#{net.cluster_id}",
        'circuit_id'=>circuit_id,'occurrence_path'=>(observed_options['run_mode'] == 'flat' && circuit.name == raw_identity['top_cell']) ? raw_identity['top_cell'] : "definition:#{circuit_id}",
        'coordinate_frame'=>frame,'dbu_um'=>dbu,'query_status'=>'NO_NET_TERMINAL_REFERENCE','region_ids'=>[],
        'physical_open_inferred'=>false,'retrieval_method'=>'LayoutToNetlist.shapes_of_terminal','additional_transform'=>'IDENTITY'}
      ref = nil
      net.each_terminal { |candidate| ref = candidate if candidate.device.id == device.id && candidate.terminal_id == terminal.id } unless net.nil?
      if native_l2n.nil? || !native_l2n.respond_to?(:shapes_of_terminal)
        query['query_status'] = 'UNSUPPORTED_API'
      elsif observed_options['run_mode'] != 'flat' || circuit.name != raw_identity['top_cell']
        query['query_status'] = 'HIERARCHY_QUERY_LIMITATION'
      elsif ref
        begin
          chunks = native_l2n.shapes_of_terminal(ref)
          pending = []
          (chunks || {}).each do |index, region|
            raise 'Unknown native terminal layer' unless native_layers[index]
            polygons = []
            region.each do |polygon|
              polygon_count += 1
              raise 'Native polygon limit exceeded' if polygon_count > 100000
              outer = []; polygon.each_point_hull { |point| outer << [point.x,point.y] }
              holes = (0...polygon.holes).map do |hole|
                ring = []; polygon.each_point_hole(hole) { |point| ring << [point.x,point.y] }; ring
              end
              vertex_count += outer.size + holes.map(&:size).sum
              raise 'Native vertex limit exceeded' if vertex_count > 1000000
              polygons << {'outer_dbu'=>outer,'holes_dbu'=>holes}
            end
            next if polygons.empty?
            pending << {'id'=>"#{query['id']}.layer#{index}",'database_id'=>database_id,'layer_id'=>native_layers[index]['id'],
              'circuit_id'=>circuit_id,'occurrence_path'=>query['occurrence_path'],'coordinate_frame'=>frame,'dbu_um'=>dbu,
              'polygons'=>polygons,'native_domain_id'=>nil,
              'provenance'=>{'device_id'=>query['device_id'],'terminal_role'=>terminal.name,'method'=>'LayoutToNetlist.shapes_of_terminal'}}
          end
          query['region_ids'] = pending.map { |region| region['id'] }
          raw_regions.concat(pending)
          query['query_status'] = pending.empty? ? 'EMPTY_NATIVE_QUERY' : 'OBSERVED'
        rescue => error
          query['query_status'] = error.message.include?('limit exceeded') ? 'LIMIT_EXCEEDED' : 'QUERY_ERROR'
          query['error'] = {'type'=>error.class.name,'message'=>error.message}
        end
      end
      raw_queries << query
'''

RESULT_FIELDS=r'''
  'mode_observation'=>mode_observation,'layer_registry'=>raw_layers,'terminal_observations'=>raw_queries,
  'observation_scope'=>{'netlist_side'=>'LAYOUT_EXTRACTED','run_mode'=>observed_options['run_mode'],
    'database_stage'=>'in_memory_pre_rfmos_alias','saved_database_relation'=>'post_alias_identity_not_established',
    'occurrence_expansion'=>(observed_options['run_mode'] == 'flat' && raw_circuits.size == 1 && raw_circuits.first['name'] == raw_identity['top_cell']) ? 'FLAT_ROOT' : 'UNAVAILABLE',
    'parent_obligations'=>parent_obligations},
'''
