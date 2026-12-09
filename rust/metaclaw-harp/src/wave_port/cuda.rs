//! Host serialization for the wave source and time-record CUDA ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SourceDescriptor {
    pub field: u64,
    pub indices: u64,
    pub coefficients: u64,
    pub waveform: u64,
    pub step: u64,
    pub count: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RecordDescriptor {
    pub electric: u64,
    pub magnetic: u64,
    pub e_offsets: u64,
    pub e_indices: u64,
    pub e_weights: u64,
    pub h_offsets: u64,
    pub h_indices: u64,
    pub h_weights: u64,
    pub record: u64,
    pub step: u64,
    pub channels: u64,
}
fn words(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|w| w.to_le_bytes()).collect()
}
impl SourceDescriptor {
    pub fn bytes(self) -> Vec<u8> {
        words(&[
            self.field,
            self.indices,
            self.coefficients,
            self.waveform,
            self.step,
            self.count,
        ])
    }
}
impl RecordDescriptor {
    pub fn bytes(self) -> Vec<u8> {
        words(&[
            self.electric,
            self.magnetic,
            self.e_offsets,
            self.e_indices,
            self.e_weights,
            self.h_offsets,
            self.h_indices,
            self.h_weights,
            self.record,
            self.step,
            self.channels,
        ])
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_descriptor_words() {
        assert_eq!(std::mem::size_of::<SourceDescriptor>(), 48);
        assert_eq!(std::mem::size_of::<RecordDescriptor>(), 88);
        let src = SourceDescriptor {
            field: 1,
            indices: 2,
            coefficients: 3,
            waveform: 4,
            step: 5,
            count: 6,
        };
        assert_eq!(src.bytes(), words(&[1, 2, 3, 4, 5, 6]));
        let rec = RecordDescriptor {
            electric: 1,
            magnetic: 2,
            e_offsets: 3,
            e_indices: 4,
            e_weights: 5,
            h_offsets: 6,
            h_indices: 7,
            h_weights: 8,
            record: 9,
            step: 10,
            channels: 11,
        };
        assert_eq!(rec.bytes(), words(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]));
    }
}
