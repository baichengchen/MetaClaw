"""
Evaluation Module for S-parameter Prediction
Mock implementation that would interface with CNN/MLP ensemble in production
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
from scipy import signal, interpolate
import json

from .pattern_generator import MetasurfacePattern
from .guidance_translator import SParameterTarget
from .skill_profiles import normalize_pattern_family


@dataclass
class EMResponse:
    """Electromagnetic response prediction results"""
    frequency_points: np.ndarray  # GHz
    s11_magnitude: np.ndarray
    s11_phase: np.ndarray
    s21_magnitude: np.ndarray
    s21_phase: np.ndarray
    s12_magnitude: Optional[np.ndarray] = None
    s12_phase: Optional[np.ndarray] = None
    s22_magnitude: Optional[np.ndarray] = None
    s22_phase: Optional[np.ndarray] = None
    confidence_score: float = 0.0
    prediction_time_ms: float = 0.0

    def to_dict(self) -> Dict:
        """Convert to dictionary format"""
        data = {
            "frequency_points": self.frequency_points.tolist(),
            "s11_magnitude": self.s11_magnitude.tolist(),
            "s11_phase": self.s11_phase.tolist(),
            "s21_magnitude": self.s21_magnitude.tolist(),
            "s21_phase": self.s21_phase.tolist(),
            "confidence_score": self.confidence_score,
            "prediction_time_ms": self.prediction_time_ms
        }
        if self.s12_magnitude is not None:
            data["s12_magnitude"] = self.s12_magnitude.tolist()
            data["s12_phase"] = self.s12_phase.tolist()
        if self.s22_magnitude is not None:
            data["s22_magnitude"] = self.s22_magnitude.tolist()
            data["s22_phase"] = self.s22_phase.tolist()
        return data

    def get_bandwidth(self, threshold_dB: float = -10) -> float:
        """Calculate bandwidth at specified threshold"""
        s21_dB = 20 * np.log10(self.s21_magnitude)
        indices = np.where(s21_dB > threshold_dB)[0]
        if len(indices) > 0:
            freq_range = self.frequency_points[indices[-1]] - self.frequency_points[indices[0]]
            return freq_range
        return 0.0

    def get_center_frequency(self) -> float:
        """Find center frequency of main resonance"""
        # Find peak in S21
        peak_idx = np.argmax(self.s21_magnitude)
        return self.frequency_points[peak_idx]

    def get_efficiency(self) -> float:
        """Calculate transmission/reflection efficiency"""
        peak_s21 = np.max(self.s21_magnitude)
        return peak_s21 ** 2 * 100  # Convert to percentage


class EvaluationModule:
    """Mock evaluation module for predicting EM response from patterns"""

    def __init__(self):
        self.model_loaded = False
        self.prediction_cache = {}
        self._initialize_mock_model()

    def _initialize_mock_model(self):
        """Initialize mock ML model parameters"""
        # In real implementation, this would load trained CNN/MLP ensemble
        self.model_loaded = True
        self.feature_extractors = {
            'geometry': self._extract_geometry_features,
            'frequency': self._extract_frequency_features,
            'topology': self._extract_topology_features
        }

    def predict_response(self, pattern: MetasurfacePattern,
                        frequency_range: Tuple[float, float],
                        n_points: int = 201) -> EMResponse:
        """Predict EM response for given pattern"""
        import time
        start_time = time.time()

        # Check cache first
        pattern_hash = self._compute_pattern_hash(pattern)
        cache_key = f"{pattern_hash}_{frequency_range}_{n_points}"

        if cache_key in self.prediction_cache:
            cached_response = self.prediction_cache[cache_key]
            cached_response.prediction_time_ms = 0.1  # Cache hit is fast
            return cached_response

        # Extract features from pattern
        features = self._extract_pattern_features(pattern)

        # Generate frequency points
        frequencies = np.linspace(frequency_range[0], frequency_range[1], n_points)

        # Mock prediction based on pattern type and features
        response = self._mock_predict(pattern, features, frequencies)

        # Add timing and confidence
        prediction_time = (time.time() - start_time) * 1000  # ms
        response.prediction_time_ms = prediction_time
        response.confidence_score = self._calculate_confidence(features)

        # Cache the result
        self.prediction_cache[cache_key] = response

        return response

    def _extract_pattern_features(self, pattern: MetasurfacePattern) -> Dict:
        """Extract relevant features from pattern for prediction"""
        features = {}

        # Geometry features
        features.update(self._extract_geometry_features(pattern))

        # Frequency-domain features
        features.update(self._extract_frequency_features(pattern))

        # Topology features
        features.update(self._extract_topology_features(pattern))

        return features

    def _extract_geometry_features(self, pattern: MetasurfacePattern) -> Dict:
        """Extract geometric features"""
        matrix = pattern.pattern_matrix

        features = {
            'metal_fraction': np.mean(matrix > 0.5),
            'pattern_area': np.sum(matrix > 0.5) / matrix.size,
            'centroid_x': np.mean(np.where(matrix > 0.5)[1]) / matrix.shape[1],
            'centroid_y': np.mean(np.where(matrix > 0.5)[0]) / matrix.shape[0],
            'perimeter_ratio': self._calculate_perimeter_ratio(matrix),
            'compactness': self._calculate_compactness(matrix)
        }

        return features

    def _extract_frequency_features(self, pattern: MetasurfacePattern) -> Dict:
        """Extract frequency-domain features using FFT"""
        matrix = pattern.pattern_matrix

        # 2D FFT
        fft_pattern = np.fft.fft2(matrix)
        fft_magnitude = np.abs(fft_pattern)

        # Get dominant spatial frequencies
        fft_center = np.fft.fftshift(fft_magnitude)
        center_idx = np.array(fft_center.shape) // 2

        # Radial profile
        radial_profile = self._compute_radial_profile(fft_center, center_idx)

        features = {
            'dominant_spatial_freq': np.argmax(radial_profile[1:]) + 1,
            'spectral_bandwidth': self._calculate_spectral_bandwidth(radial_profile),
            'dc_component': fft_magnitude[0, 0] / np.sum(fft_magnitude),
            'spectral_centroid': self._calculate_spectral_centroid(radial_profile)
        }

        return features

    def _extract_topology_features(self, pattern: MetasurfacePattern) -> Dict:
        """Extract topological features"""
        matrix = (pattern.pattern_matrix > 0.5).astype(np.uint8)

        # Connected components analysis
        from scipy import ndimage
        labeled, n_components = ndimage.label(matrix)

        features = {
            'n_components': n_components,
            'largest_component_size': np.max(np.bincount(labeled.flat)[1:]) if n_components > 0 else 0,
            'connectivity': 1.0 if n_components == 1 else 0.5,
            'euler_number': self._calculate_euler_number(matrix)
        }

        return features

    def _mock_predict(self, pattern: MetasurfacePattern,
                     features: Dict, frequencies: np.ndarray) -> EMResponse:
        """Mock prediction based on pattern type and features"""

        # Base response characteristics from pattern type
        pattern_metadata = getattr(pattern, "metadata", {}) or {}
        pattern_type = normalize_pattern_family(
            pattern_metadata.get("pattern_family") or getattr(pattern, "pattern_type", "cross_dipole"),
            default="cross_dipole",
        )

        if pattern_type == 'cross_dipole':
            response = self._predict_cross_dipole_response(features, frequencies)
        elif pattern_type == 'patch_array':
            response = self._predict_patch_response(features, frequencies)
        elif pattern_type == 'split_ring_resonator':
            response = self._predict_srr_response(features, frequencies)
        elif pattern_type == 'passive_cuboid':
            response = self._predict_srr_response(features, frequencies)
        elif pattern_type == 'resistive_square_loop':
            response = self._predict_absorber_response(features, frequencies)
        else:
            response = self._predict_generic_response(features, frequencies)

        return response

    def _predict_cross_dipole_response(self, features: Dict,
                                     frequencies: np.ndarray) -> EMResponse:
        """Predict response for cross dipole pattern"""
        # Resonance frequency depends on metal fraction and geometry
        f0 = 70 * (1 - features['metal_fraction'] * 0.3)  # GHz
        Q = 10 / (1 + features['perimeter_ratio'])

        # Generate response
        delta_f = frequencies - f0
        resonance = 1 / (1 + (2 * Q * delta_f / f0) ** 2)

        s21_mag = 0.9 * resonance
        s11_mag = np.sqrt(1 - s21_mag**2) * (1 - resonance)

        s21_phase = -180 * delta_f / f0
        s11_phase = 180 * np.ones_like(frequencies)

        return EMResponse(
            frequency_points=frequencies,
            s11_magnitude=s11_mag,
            s11_phase=s11_phase,
            s21_magnitude=s21_mag,
            s21_phase=s21_phase
        )

    def _predict_patch_response(self, features: Dict,
                               frequencies: np.ndarray) -> EMResponse:
        """Predict response for patch array pattern"""
        # Patch resonates at lower frequency due to larger size
        f0 = 60 * (1 - features['metal_fraction'] * 0.2)
        Q = 20  # Higher Q for patch

        delta_f = frequencies - f0
        resonance = 1 / (1 + (2 * Q * delta_f / f0) ** 2)

        # Reflective behavior
        s11_mag = 0.95 * resonance
        s21_mag = np.sqrt(1 - s11_mag**2)

        s11_phase = 180 - 90 * delta_f / f0
        s21_phase = np.zeros_like(frequencies)

        return EMResponse(
            frequency_points=frequencies,
            s11_magnitude=s11_mag,
            s11_phase=s11_phase,
            s21_magnitude=s21_mag,
            s21_phase=s21_phase
        )

    def _predict_srr_response(self, features: Dict,
                            frequencies: np.ndarray) -> EMResponse:
        """Predict response for split ring resonator"""
        # SRR has magnetic resonance
        f0 = 65 * np.sqrt(1 - features['metal_fraction'])
        Q = 15

        delta_f = frequencies - f0
        resonance = 1 / (1 + (2 * Q * delta_f / f0) ** 2)

        # Asymmetric response due to bianisotropy
        s21_mag = 0.85 * resonance
        s12_mag = 0.8 * resonance  # Different from S21
        s11_mag = 0.3 * (1 - resonance)

        s21_phase = 90 - 180 * delta_f / f0  # 90° phase shift
        s12_phase = s21_phase + 10  # Slight non-reciprocity
        s11_phase = 180 * np.ones_like(frequencies)

        return EMResponse(
            frequency_points=frequencies,
            s11_magnitude=s11_mag,
            s11_phase=s11_phase,
            s21_magnitude=s21_mag,
            s21_phase=s21_phase,
            s12_magnitude=s12_mag,
            s12_phase=s12_phase
        )

    def _predict_absorber_response(self, features: Dict,
                                 frequencies: np.ndarray) -> EMResponse:
        """Predict response for absorptive pattern"""
        f0 = 70
        Q = 5  # Broad absorption

        delta_f = frequencies - f0
        absorption = 1 / (1 + (delta_f / (f0/Q)) ** 2)

        # Low reflection and transmission (absorbed)
        s11_mag = 0.1 * (1 - absorption)
        s21_mag = 0.1 * (1 - absorption)

        s11_phase = 180 * np.ones_like(frequencies)
        s21_phase = np.zeros_like(frequencies)

        return EMResponse(
            frequency_points=frequencies,
            s11_magnitude=s11_mag,
            s11_phase=s11_phase,
            s21_magnitude=s21_mag,
            s21_phase=s21_phase
        )

    def _predict_generic_response(self, features: Dict,
                                frequencies: np.ndarray) -> EMResponse:
        """Generic response prediction"""
        # Use feature-based heuristics
        f0 = 70 * (1 - features['metal_fraction'] * 0.25)
        Q = 10 / (1 + features['n_components'] * 0.1)

        delta_f = frequencies - f0
        resonance = 1 / (1 + (2 * Q * delta_f / f0) ** 2)

        # Balance between transmission and reflection
        efficiency = 0.5 + 0.4 * features['connectivity']
        s21_mag = efficiency * resonance
        s11_mag = np.sqrt(1 - s21_mag**2) * (1 - resonance * 0.5)

        s21_phase = -180 * delta_f / f0
        s11_phase = 180 * np.ones_like(frequencies)

        return EMResponse(
            frequency_points=frequencies,
            s11_magnitude=s11_mag,
            s11_phase=s11_phase,
            s21_magnitude=s21_mag,
            s21_phase=s21_phase
        )

    def _calculate_perimeter_ratio(self, matrix: np.ndarray) -> float:
        """Calculate perimeter to area ratio"""
        binary = (matrix > 0.5).astype(np.uint8)

        # Find perimeter using edge detection
        from scipy import ndimage
        edges = ndimage.morphological_gradient(binary, size=3)
        perimeter = np.sum(edges)
        area = np.sum(binary)

        if area > 0:
            return perimeter / area
        return 0.0

    def _calculate_compactness(self, matrix: np.ndarray) -> float:
        """Calculate pattern compactness (circularity)"""
        binary = (matrix > 0.5).astype(np.uint8)
        area = np.sum(binary)

        if area == 0:
            return 0.0

        # Find perimeter
        from scipy import ndimage
        edges = ndimage.morphological_gradient(binary, size=3)
        perimeter = np.sum(edges)

        # Compactness = 4pi * area / perimeter^2
        if perimeter > 0:
            return 4 * np.pi * area / (perimeter ** 2)
        return 0.0

    def _compute_radial_profile(self, fft_center: np.ndarray,
                               center: np.ndarray) -> np.ndarray:
        """Compute radial profile of 2D FFT"""
        y, x = np.ogrid[:fft_center.shape[0], :fft_center.shape[1]]
        r = np.sqrt((x - center[1])**2 + (y - center[0])**2).astype(int)

        # Bin the values
        max_r = int(np.min(center))
        radial_profile = np.zeros(max_r)

        for i in range(max_r):
            mask = (r >= i) & (r < i + 1)
            if np.any(mask):
                radial_profile[i] = np.mean(fft_center[mask])

        return radial_profile

    def _calculate_spectral_bandwidth(self, radial_profile: np.ndarray) -> float:
        """Calculate bandwidth of spatial spectrum"""
        # Find FWHM
        half_max = np.max(radial_profile) / 2
        indices = np.where(radial_profile > half_max)[0]
        if len(indices) > 0:
            return indices[-1] - indices[0]
        return 0.0

    def _calculate_spectral_centroid(self, radial_profile: np.ndarray) -> float:
        """Calculate centroid of spatial spectrum"""
        freqs = np.arange(len(radial_profile))
        if np.sum(radial_profile) > 0:
            return np.sum(freqs * radial_profile) / np.sum(radial_profile)
        return 0.0

    def _calculate_euler_number(self, binary_matrix: np.ndarray) -> int:
        """Calculate Euler number (objects - holes)"""
        from scipy import ndimage

        # Count objects
        labeled_objects, n_objects = ndimage.label(binary_matrix)

        # Count holes (connected components of background)
        inverted = 1 - binary_matrix
        labeled_holes, n_holes = ndimage.label(inverted)

        # Euler number
        return n_objects - (n_holes - 1)  # Subtract 1 for outer background

    def _compute_pattern_hash(self, pattern: MetasurfacePattern) -> str:
        """Compute hash for pattern caching"""
        # Simple hash based on pattern statistics
        matrix_sum = np.sum(pattern.pattern_matrix)
        matrix_std = np.std(pattern.pattern_matrix)
        return f"{pattern.pattern_type}_{matrix_sum:.3f}_{matrix_std:.3f}"

    def _calculate_confidence(self, features: Dict) -> float:
        """Calculate confidence score for prediction"""
        # Mock confidence based on feature quality
        confidence = 0.9

        # Reduce confidence for extreme values
        if features['metal_fraction'] < 0.1 or features['metal_fraction'] > 0.9:
            confidence *= 0.8

        if features['n_components'] > 5:
            confidence *= 0.9

        if features['perimeter_ratio'] > 0.5:
            confidence *= 0.95

        return confidence

    def compare_responses(self, response1: EMResponse,
                         response2: EMResponse) -> Dict[str, float]:
        """Compare two EM responses and return similarity metrics"""
        metrics = {}

        # Ensure same frequency points
        if not np.allclose(response1.frequency_points, response2.frequency_points):
            # Interpolate response2 to response1 frequency points
            response2 = self._interpolate_response(response2, response1.frequency_points)

        # S-parameter magnitude correlation
        metrics['s11_mag_correlation'] = np.corrcoef(
            response1.s11_magnitude, response2.s11_magnitude
        )[0, 1]

        metrics['s21_mag_correlation'] = np.corrcoef(
            response1.s21_magnitude, response2.s21_magnitude
        )[0, 1]

        # RMS errors
        metrics['s11_mag_rmse'] = np.sqrt(np.mean(
            (response1.s11_magnitude - response2.s11_magnitude) ** 2
        ))

        metrics['s21_mag_rmse'] = np.sqrt(np.mean(
            (response1.s21_magnitude - response2.s21_magnitude) ** 2
        ))

        # Phase errors (account for wrapping)
        phase_diff_s11 = np.angle(np.exp(1j * np.radians(
            response1.s11_phase - response2.s11_phase
        )))
        metrics['s11_phase_rmse'] = np.degrees(np.sqrt(np.mean(phase_diff_s11 ** 2)))

        # Bandwidth comparison
        bw1 = response1.get_bandwidth()
        bw2 = response2.get_bandwidth()
        metrics['bandwidth_error'] = abs(bw1 - bw2)

        # Center frequency comparison
        fc1 = response1.get_center_frequency()
        fc2 = response2.get_center_frequency()
        metrics['center_freq_error'] = abs(fc1 - fc2)

        # Overall similarity score
        metrics['overall_similarity'] = (
            0.3 * metrics['s11_mag_correlation'] +
            0.3 * metrics['s21_mag_correlation'] +
            0.2 * (1 - metrics['s11_mag_rmse']) +
            0.2 * (1 - metrics['s21_mag_rmse'])
        )

        return metrics

    def _interpolate_response(self, response: EMResponse,
                            new_frequencies: np.ndarray) -> EMResponse:
        """Interpolate response to new frequency points"""
        # Linear interpolation for magnitude
        s11_mag_interp = np.interp(new_frequencies, response.frequency_points,
                                  response.s11_magnitude)
        s21_mag_interp = np.interp(new_frequencies, response.frequency_points,
                                  response.s21_magnitude)

        # Unwrap and interpolate phase
        s11_phase_unwrap = np.unwrap(np.radians(response.s11_phase))
        s11_phase_interp = np.degrees(np.interp(new_frequencies,
                                               response.frequency_points,
                                               s11_phase_unwrap))

        s21_phase_unwrap = np.unwrap(np.radians(response.s21_phase))
        s21_phase_interp = np.degrees(np.interp(new_frequencies,
                                               response.frequency_points,
                                               s21_phase_unwrap))

        return EMResponse(
            frequency_points=new_frequencies,
            s11_magnitude=s11_mag_interp,
            s11_phase=s11_phase_interp,
            s21_magnitude=s21_mag_interp,
            s21_phase=s21_phase_interp,
            confidence_score=response.confidence_score * 0.95  # Slightly lower due to interpolation
        )


# Standalone convenience functions for streamlit integration
def generate_em_response_advanced(pattern,
                                frequency_ghz=10.0,
                                substrate_er=4.4,
                                substrate_thickness_mm=1.6,
                                **kwargs):
    """Generate advanced EM response prediction for streamlit app"""

    # Define sweep span around center frequency.
    freq_start = frequency_ghz * 0.5
    freq_end = frequency_ghz * 1.5

    # Create evaluator
    evaluator = EvaluationModule()

    # Predict response with an explicit (start, stop) range.
    response = evaluator.predict_response(pattern, (freq_start, freq_end), n_points=101)
    frequencies = response.frequency_points

    # Convert to dictionary format expected by streamlit
    result = {
        'frequencies': frequencies,
        's11': response.s11_magnitude * np.exp(1j * np.deg2rad(response.s11_phase)),
        's21': response.s21_magnitude * np.exp(1j * np.deg2rad(response.s21_phase)),
        'confidence': response.confidence_score,
        'resonance_frequency': frequency_ghz,  # Simplified
        'bandwidth': 2.0,  # GHz
        'pattern_type': getattr(pattern, 'pattern_type', 'unknown')
    }

    return result
