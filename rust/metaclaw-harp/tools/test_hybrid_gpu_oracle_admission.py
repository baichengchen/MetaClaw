"""CPU-only admission tests; no context, native launch, or fixture rebuild."""
import unittest
import numpy as np
try:
    from make_hybrid_gpu_oracle import require_tensor_admission
except ModuleNotFoundError as error:  # HARP-033: the oracle script is archived
    raise unittest.SkipTest('make_hybrid_gpu_oracle.py is archived with the Python HARP solver') from error

class TensorAdmissionTests(unittest.TestCase):
    def fixture(self):
        return dict(ne=240,nh=450,local={'local_indices':list(range(6)),
                    'local_h':list(range(12))},arrays={'e':np.zeros(240)})
    def test_bounded_fixture(self):
        self.assertLess(require_tensor_admission(self.fixture()),64*2**20)
    def test_oversized_input_refused_before_cuda(self):
        value=self.fixture();value['arrays']['unexpected']=np.zeros(2200000,dtype=np.uint8)
        with self.assertRaisesRegex(ValueError,'admission cap'):
            require_tensor_admission(value)
    def test_unsupported_local_dimensions_refused(self):
        value=self.fixture();value['local']['local_indices']=list(range(33))
        with self.assertRaisesRegex(ValueError,'Small diagnostic'):
            require_tensor_admission(value)
if __name__=='__main__':unittest.main()
