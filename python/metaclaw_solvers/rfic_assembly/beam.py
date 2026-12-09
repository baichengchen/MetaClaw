"""Frozen actual model arrays -> loaded waves -> coherent vector beam objective."""
from copy import deepcopy
import numpy as np
from metaclaw_core.rfdesign.conventions import bits_from_word
from metaclaw_solvers.rfic_inverse.coupling import finite_array, frequencies
from .network import reduce_electronics, solve_loaded
from .radiation import validate_field_bundle, reconstruct, peak_metrics


class ModelBeamEvaluator:
    """No solver launches. Missing physical models cannot fall back to ideal signs.

    Arrays are [frequency,17,17] and [channel,state,frequency,2,2].
    Target indices are explicit samples, not interpolated requested directions.
    Call results preserve sampled scope; RF requirement qualification is external.
    """
    def __init__(self, *, model_identity, frequency_hz, distribution_s, channel_states,
                 field_bundles, target_sample_indices, available_power_w,
                 source_reflection=0j, required_scope='antenna_subsystem'):
        self.identity=deepcopy(model_identity)
        if not isinstance(self.identity,dict) or not self.identity:
            raise ValueError('Frozen model identity required')
        self.frequency=frequencies(frequency_hz)
        self.distribution=finite_array(distribution_s,ndim=3).copy()
        self.channels=finite_array(channel_states,ndim=5).copy()
        n=len(self.frequency)
        if self.distribution.shape!=(n,17,17) or self.channels.shape!=(16,2,n,2,2):
            raise ValueError('Complete frequency, channel and actual binary state axes required')
        if not field_bundles or len(field_bundles)!=n:
            raise ValueError('FINITE_APERTURE_NETWORK_AND_VECTOR_FIELD_BASIS_MISSING')
        if len(target_sample_indices)!=n:
            raise ValueError('One declared target sample for each frequency required')
        if required_scope not in ('antenna_subsystem','complete_assembly','assembly_with_bounded_omissions'):
            raise ValueError('Known radiation scope required')
        self.bundles=deepcopy(field_bundles)
        self.indices=list(target_sample_indices)
        self.power=available_power_w
        self.reflection=source_reflection
        self.scope=required_scope
        common=None
        for k,bundle in enumerate(self.bundles):
            validation=validate_field_bundle(bundle,bundle['network_s'])
            if bundle['frequency_hz']!=self.frequency[k]:
                raise ValueError('Field frequency differs from circuit frequency')
            if not np.all(np.asarray(bundle['reference_impedance_ohm'])==50):
                raise ValueError('Current composed electronics boundary requires 50 ohm; renormalize explicitly')
            identity={key:bundle['binding'][key] for key in ('design_id','design_revision_id','architecture','technology_id')}
            if common is not None and common!=identity:
                raise ValueError('Field frequency models have different design identity')
            if any(self.identity.get(key)!=value for key,value in identity.items()):
                raise ValueError('Admitted model identity differs from field design binding')
            common=identity
            if validation['radiation_scope']!=required_scope:
                raise ValueError('Radiation scope differs from requested assessment')
            i=self.indices[k]
            if type(i) is not int or not 0<=i<len(bundle['theta_rad']):
                raise ValueError('Target sample index outside evaluated angular domain')
        # Validate source convention/budget before any candidate enumeration.
        reduce_electronics(self.distribution[0],self.channels[:,0,0],self.power,self.reflection)

    def __call__(self,word):
        bits=bits_from_word(word)
        values=[]
        for k,bundle in enumerate(self.bundles):
            channels=self.channels[np.arange(16),bits,k]
            reduced=reduce_electronics(self.distribution[k],channels,self.power,self.reflection)
            loaded=solve_loaded(reduced,bundle['network_s'])
            pattern=reconstruct(bundle,loaded['incident_sqrt_w'],loaded['reflected_sqrt_w'],self.power)
            i=self.indices[k]
            values.append({'frequency_hz':float(self.frequency[k]),'target_sample_index':i,
                           'target_eirp_w':float(pattern['eirp_w'][i]),'loaded':loaded,'pattern':pattern})
        return {'model_identity':deepcopy(self.identity),'word':word,'validity':'valid',
                'objective_w':min(v['target_eirp_w'] for v in values),
                'requirements':[{'id':'physical_transmitter_qualification','outcome':'not_evaluated'}],
                'frequency_results':values,'radiation_scope':self.scope,
                'scope':'minimum EIRP at declared angular samples; no physical or continuous-angle qualification'}
