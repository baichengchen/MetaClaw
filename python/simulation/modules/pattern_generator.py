"""
Mock Pattern Generation Module
Simulates metasurface pattern generation based on guidance parameters
In a real implementation, this would interface with a diffusion model or GAN
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import cv2
from PIL import Image
import json

from .guidance_translator import GenerationGuidance
from .skill_profiles import normalize_pattern_family


@dataclass
class MetasurfacePattern:
    """Represents a generated metasurface pattern"""
    pattern_matrix: np.ndarray  # Binary or grayscale pattern
    unit_cell_size: Tuple[float, float]  # Physical dimensions in mm
    pattern_type: str
    generation_params: Dict
    metadata: Dict

    def to_image(self, dpi: int = 300) -> Image.Image:
        """Convert pattern to PIL Image"""
        # Normalize to 0-255
        if self.pattern_matrix.max() <= 1:
            img_array = (self.pattern_matrix * 255).astype(np.uint8)
        else:
            img_array = self.pattern_matrix.astype(np.uint8)
        return Image.fromarray(img_array)

    def save_pattern(self, filepath: str, format: str = 'png') -> None:
        """Save pattern to file"""
        img = self.to_image()
        img.save(filepath, format=format)


class PatternGenerator:
    """Mock pattern generator that creates metasurface patterns"""

    def __init__(self, resolution: int = 256):
        self.resolution = resolution  # Pattern resolution in pixels
        self.pattern_library = self._initialize_pattern_library()

    def generate_pattern(self, guidance: GenerationGuidance,
                        pattern_id: Optional[str] = None) -> MetasurfacePattern:
        """Generate a metasurface pattern based on guidance"""

        # Extract parameters
        requested_pattern_type = guidance.pattern_type
        pattern_type = normalize_pattern_family(requested_pattern_type, default="cross_dipole")
        element_size = (
            guidance.physical_constraints['element_width_mm'],
            guidance.physical_constraints['element_height_mm']
        )

        # Generate base pattern
        if pattern_type in self.pattern_library:
            pattern_matrix = self._generate_base_pattern(pattern_type, guidance)
        else:
            pattern_matrix = self._generate_generic_pattern(guidance)

        # Apply constraints
        pattern_matrix = self._apply_fabrication_constraints(
            pattern_matrix,
            guidance.physical_constraints['min_feature_size_mm'],
            element_size
        )

        # Add metadata
        metadata = {
            'pattern_id': pattern_id or self._generate_pattern_id(),
            'guidance_hash': hash(str(guidance.to_json())),
            'generation_timestamp': str(np.datetime64('now')),
            'pattern_type': pattern_type,
            'pattern_family': pattern_type,
            'requested_pattern_type': requested_pattern_type,
        }

        return MetasurfacePattern(
            pattern_matrix=pattern_matrix,
            unit_cell_size=element_size,
            pattern_type=pattern_type,
            generation_params=guidance.fabrication_constraints,
            metadata=metadata
        )

    def _initialize_pattern_library(self) -> Dict:
        """Initialize library of basic pattern types"""
        return {
            'cross_dipole': self._create_cross_dipole,
            'patch_array': self._create_patch_array,
            'split_ring_resonator': self._create_split_ring,
            'passive_cuboid': self._create_split_ring,
            'resistive_square_loop': self._create_square_loop,
            'jerusalem_cross': self._create_jerusalem_cross,
            'circular_patch': self._create_circular_patch,
            'meander_line': self._create_meander_line,
            'phase_gradient_array': self._create_phase_gradient,
            'geometric_phase_element': self._create_geometric_phase
        }

    def _generate_base_pattern(self, pattern_type: str,
                              guidance: GenerationGuidance) -> np.ndarray:
        """Generate base pattern of specified type"""
        pattern_func = self.pattern_library[pattern_type]
        return pattern_func(guidance)

    def _create_cross_dipole(self, guidance: GenerationGuidance) -> np.ndarray:
        """Create a cross dipole pattern"""
        pattern = np.zeros((self.resolution, self.resolution))
        center = self.resolution // 2

        # Extract dimensions from guidance
        arm_length = int(self.resolution * 0.7)  # 70% of cell
        arm_width = int(self.resolution * 0.1)   # 10% of cell

        # Horizontal arm
        pattern[center-arm_width//2:center+arm_width//2,
                center-arm_length//2:center+arm_length//2] = 1

        # Vertical arm
        pattern[center-arm_length//2:center+arm_length//2,
                center-arm_width//2:center+arm_width//2] = 1

        return pattern

    def _create_patch_array(self, guidance: GenerationGuidance) -> np.ndarray:
        """Create a patch array pattern"""
        pattern = np.zeros((self.resolution, self.resolution))

        # Single patch in center
        patch_size = int(self.resolution * 0.6)
        start = (self.resolution - patch_size) // 2
        pattern[start:start+patch_size, start:start+patch_size] = 1

        # Add feed line
        feed_width = int(self.resolution * 0.05)
        feed_length = int(self.resolution * 0.2)
        center = self.resolution // 2
        pattern[center-feed_width//2:center+feed_width//2,
                0:feed_length] = 1

        return pattern

    def _create_split_ring(self, guidance: GenerationGuidance) -> np.ndarray:
        """Create a split ring resonator pattern"""
        pattern = np.zeros((self.resolution, self.resolution))
        center = self.resolution // 2

        # Outer ring
        outer_radius = int(self.resolution * 0.4)
        inner_radius = int(self.resolution * 0.3)
        gap_angle = 30  # degrees

        # Create ring using polar coordinates
        y, x = np.ogrid[:self.resolution, :self.resolution]
        dist_from_center = np.sqrt((x - center)**2 + (y - center)**2)
        angle = np.arctan2(y - center, x - center) * 180 / np.pi

        # Ring mask
        ring_mask = (dist_from_center >= inner_radius) & (dist_from_center <= outer_radius)
        # Gap mask
        gap_mask = (angle > -gap_angle/2) & (angle < gap_angle/2)

        pattern[ring_mask & ~gap_mask] = 1

        return pattern

    def _create_square_loop(self, guidance: GenerationGuidance) -> np.ndarray:
        """Create a square loop pattern for absorption"""
        pattern = np.zeros((self.resolution, self.resolution))

        # Outer square
        outer_size = int(self.resolution * 0.8)
        line_width = int(self.resolution * 0.1)
        start_outer = (self.resolution - outer_size) // 2

        # Draw square loop
        pattern[start_outer:start_outer+line_width,
                start_outer:start_outer+outer_size] = 1
        pattern[start_outer+outer_size-line_width:start_outer+outer_size,
                start_outer:start_outer+outer_size] = 1
        pattern[start_outer:start_outer+outer_size,
                start_outer:start_outer+line_width] = 1
        pattern[start_outer:start_outer+outer_size,
                start_outer+outer_size-line_width:start_outer+outer_size] = 1

        # Add resistive loading (represented as partial transparency)
        if guidance.fabrication_constraints.get('resistive_loading', False):
            pattern[pattern == 1] = 0.7  # Represents lossy material

        return pattern

    def _create_jerusalem_cross(self, guidance: GenerationGuidance) -> np.ndarray:
        """Create a Jerusalem cross pattern"""
        pattern = np.zeros((self.resolution, self.resolution))
        center = self.resolution // 2

        # Main cross
        main_length = int(self.resolution * 0.6)
        main_width = int(self.resolution * 0.1)

        # Horizontal
        pattern[center-main_width//2:center+main_width//2,
                center-main_length//2:center+main_length//2] = 1
        # Vertical
        pattern[center-main_length//2:center+main_length//2,
                center-main_width//2:center+main_width//2] = 1

        # Small crosses at ends
        small_length = int(self.resolution * 0.2)
        small_width = int(self.resolution * 0.05)

        # Top cross
        top_center = center - main_length//2 + small_length//2
        pattern[top_center-small_width//2:top_center+small_width//2,
                center-small_length//2:center+small_length//2] = 1
        pattern[top_center-small_length//2:top_center+small_length//2,
                center-small_width//2:center+small_width//2] = 1

        # Bottom cross
        bot_center = center + main_length//2 - small_length//2
        pattern[bot_center-small_width//2:bot_center+small_width//2,
                center-small_length//2:center+small_length//2] = 1
        pattern[bot_center-small_length//2:bot_center+small_length//2,
                center-small_width//2:center+small_width//2] = 1

        # Left cross
        left_center = center - main_length//2 + small_length//2
        pattern[center-small_length//2:center+small_length//2,
                left_center-small_width//2:left_center+small_width//2] = 1
        pattern[center-small_width//2:center+small_width//2,
                left_center-small_length//2:left_center+small_length//2] = 1

        # Right cross
        right_center = center + main_length//2 - small_length//2
        pattern[center-small_length//2:center+small_length//2,
                right_center-small_width//2:right_center+small_width//2] = 1
        pattern[center-small_width//2:center+small_width//2,
                right_center-small_length//2:right_center+small_length//2] = 1

        return pattern

    def _create_circular_patch(self, guidance: GenerationGuidance) -> np.ndarray:
        """Create a circular patch pattern"""
        pattern = np.zeros((self.resolution, self.resolution))
        center = self.resolution // 2
        radius = int(self.resolution * 0.35)

        y, x = np.ogrid[:self.resolution, :self.resolution]
        mask = (x - center)**2 + (y - center)**2 <= radius**2
        pattern[mask] = 1

        return pattern

    def _create_meander_line(self, guidance: GenerationGuidance) -> np.ndarray:
        """Create a meander line pattern"""
        pattern = np.zeros((self.resolution, self.resolution))

        line_width = int(self.resolution * 0.05)
        spacing = int(self.resolution * 0.15)

        # Create meander pattern
        y_pos = spacing
        direction = 1
        while y_pos < self.resolution - spacing:
            if direction == 1:
                pattern[y_pos:y_pos+line_width, spacing:-spacing] = 1
            else:
                pattern[y_pos:y_pos+line_width, spacing:-spacing] = 1

            # Vertical connections
            if y_pos + spacing < self.resolution - spacing:
                if direction == 1:
                    pattern[y_pos:y_pos+spacing, -spacing-line_width:-spacing] = 1
                else:
                    pattern[y_pos:y_pos+spacing, spacing:spacing+line_width] = 1

            y_pos += spacing
            direction *= -1

        return pattern

    def _create_phase_gradient(self, guidance: GenerationGuidance) -> np.ndarray:
        """Create phase gradient array for beam steering"""
        pattern = np.zeros((self.resolution, self.resolution))

        # Create gradient of element sizes
        n_elements = 8
        element_spacing = self.resolution // n_elements

        for i in range(n_elements):
            # Element size varies with position for phase gradient
            size_factor = 0.3 + 0.4 * i / n_elements
            element_size = int(element_spacing * size_factor)

            x_pos = i * element_spacing + (element_spacing - element_size) // 2
            y_center = self.resolution // 2

            pattern[y_center-element_size//2:y_center+element_size//2,
                   x_pos:x_pos+element_size] = 1

        return pattern

    def _create_geometric_phase(self, guidance: GenerationGuidance) -> np.ndarray:
        """Create geometric phase element for metalens"""
        pattern = np.zeros((self.resolution, self.resolution))
        center = self.resolution // 2

        # Create rectangular nanofin rotated by angle
        # Angle depends on position for metalens functionality
        fin_length = int(self.resolution * 0.5)
        fin_width = int(self.resolution * 0.15)

        # For demonstration, create a 45-degree rotated rectangle
        angle = 45  # This would vary across the metalens

        # Create rectangle
        rect = np.zeros((self.resolution, self.resolution))
        rect[center-fin_width//2:center+fin_width//2,
             center-fin_length//2:center+fin_length//2] = 1

        # Rotate
        M = cv2.getRotationMatrix2D((center, center), angle, 1)
        pattern = cv2.warpAffine(rect, M, (self.resolution, self.resolution))

        return pattern

    def _create_generic_pattern(self, guidance: GenerationGuidance) -> np.ndarray:
        """Create a generic resonator pattern"""
        # Combination of simple shapes
        pattern = self._create_cross_dipole(guidance) * 0.5
        pattern += self._create_square_loop(guidance) * 0.5
        pattern = np.clip(pattern, 0, 1)
        return pattern

    def _apply_fabrication_constraints(self, pattern: np.ndarray,
                                     min_feature_mm: float,
                                     element_size_mm: Tuple[float, float]) -> np.ndarray:
        """Apply fabrication constraints to pattern"""
        # Calculate minimum feature size in pixels
        pixels_per_mm = self.resolution / max(element_size_mm)
        min_feature_pixels = int(min_feature_mm * pixels_per_mm)

        if min_feature_pixels > 1:
            # Morphological operations to ensure minimum feature size
            kernel = np.ones((min_feature_pixels, min_feature_pixels), np.uint8)

            # Convert to binary
            binary_pattern = (pattern > 0.5).astype(np.uint8)

            # Opening to remove small features
            opened = cv2.morphologyEx(binary_pattern, cv2.MORPH_OPEN, kernel)

            # Closing to fill small gaps
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

            pattern = closed.astype(float)

        return pattern

    def _generate_pattern_id(self) -> str:
        """Generate unique pattern ID"""
        return f"PAT_{np.random.randint(10000, 99999)}"

    def create_pattern_variations(self, base_pattern: MetasurfacePattern,
                                n_variations: int = 5) -> list[MetasurfacePattern]:
        """Create variations of a base pattern for optimization"""
        variations = []

        for i in range(n_variations):
            # Apply random modifications
            varied_pattern = base_pattern.pattern_matrix.copy()

            # Random scaling
            scale_factor = 0.9 + 0.2 * np.random.random()
            new_size = int(self.resolution * scale_factor)
            if new_size != self.resolution:
                varied_pattern = cv2.resize(varied_pattern, (new_size, new_size))
                # Pad or crop to original size
                if new_size < self.resolution:
                    pad = (self.resolution - new_size) // 2
                    padded = np.zeros((self.resolution, self.resolution))
                    padded[pad:pad+new_size, pad:pad+new_size] = varied_pattern
                    varied_pattern = padded
                else:
                    crop = (new_size - self.resolution) // 2
                    varied_pattern = varied_pattern[crop:crop+self.resolution,
                                                  crop:crop+self.resolution]

            # Random rotation for non-symmetric patterns
            if base_pattern.generation_params.get('symmetry') == 'none':
                angle = np.random.randint(0, 360)
                M = cv2.getRotationMatrix2D((self.resolution//2, self.resolution//2), angle, 1)
                varied_pattern = cv2.warpAffine(varied_pattern, M, (self.resolution, self.resolution))

            # Add slight noise
            noise = np.random.normal(0, 0.05, varied_pattern.shape)
            varied_pattern = np.clip(varied_pattern + noise, 0, 1)

            # Create new pattern object
            variation = MetasurfacePattern(
                pattern_matrix=varied_pattern,
                unit_cell_size=base_pattern.unit_cell_size,
                pattern_type=base_pattern.pattern_type,
                generation_params=base_pattern.generation_params.copy(),
                metadata={
                    **base_pattern.metadata,
                    'variation_id': f"{base_pattern.metadata['pattern_id']}_v{i}",
                    'base_pattern_id': base_pattern.metadata['pattern_id']
                }
            )
            variations.append(variation)

        return variations


# Standalone convenience functions for streamlit integration
def generate_realistic_pattern(pattern_type='cross_dipole',
                             cell_width_mm=10.0,
                             cell_height_mm=10.0,
                             substrate_er=4.4,
                             frequency_ghz=10.0,
                             density=0.5,
                             **kwargs):
    """Generate a realistic metasurface pattern for streamlit app"""

    from .guidance_translator import GenerationGuidance

    # Create guidance from parameters
    guidance = GenerationGuidance(
        pattern_type=pattern_type,
        density=density,
        frequency_band=(frequency_ghz * 0.8, frequency_ghz * 1.2),
        fabrication_constraints={
            "min_feature_size_um": 50,
            "aspect_ratio_max": 10,
            "etching_tolerance_um": 5
        }
    )

    # Create pattern generator
    generator = PatternGenerator()

    # Generate pattern
    pattern = generator.generate_pattern(guidance)

    return pattern
