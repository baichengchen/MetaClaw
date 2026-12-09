"""
Guidance Translation Module
Converts user design constraints into generation guidance parameters
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

@dataclass
class SParameterTarget:
    """Target S-parameter specifications"""
    frequency_ghz: float = 10.0
    s11_target_db: float = -20.0  # Return loss target
    s21_target_db: float = -3.0   # Insertion loss target
    phase_target_deg: float = 0.0  # Phase target
    bandwidth_ghz: float = 2.0    # Operating bandwidth
    polarization: str = "linear"  # linear, circular, elliptical

@dataclass
class GenerationGuidance:
    """Guidance parameters for pattern generation"""
    pattern_type: str = "cross_dipole"
    density: float = 0.5
    symmetry: str = "4-fold"
    size_variation: float = 0.1
    spacing_uniform: bool = True
    material_index: int = 1
    fabrication_constraints: Dict = None
    optimization_targets: List[str] = None
    frequency_band: Tuple[float, float] = (8.0, 12.0)
    physical_constraints: Dict = None

    def __post_init__(self):
        if self.fabrication_constraints is None:
            self.fabrication_constraints = {
                "min_feature_size_um": 50,
                "aspect_ratio_max": 10,
                "etching_tolerance_um": 5,
                "resistive_loading": False
            }
        if self.optimization_targets is None:
            self.optimization_targets = ["transmission", "phase_control"]
        if self.physical_constraints is None:
            self.physical_constraints = {
                "element_width_mm": 10.0,
                "element_height_mm": 10.0,
                "min_feature_size_mm": 0.05
            }

    def to_json(self):
        """Convert guidance to JSON representation"""
        return {
            "pattern_type": self.pattern_type,
            "density": self.density,
            "symmetry": self.symmetry,
            "size_variation": self.size_variation,
            "spacing_uniform": self.spacing_uniform,
            "material_index": self.material_index,
            "fabrication_constraints": self.fabrication_constraints,
            "optimization_targets": self.optimization_targets,
            "frequency_band": self.frequency_band,
            "physical_constraints": self.physical_constraints
        }

def translate_design_constraints_to_guidance(constraints: Dict) -> GenerationGuidance:
    """Convert user design constraints to generation guidance"""

    # Extract pattern type
    pattern_type = constraints.get("pattern_type", "cross_dipole")

    # Extract frequency information
    freq_ghz = constraints.get("frequency_ghz", 10.0)
    freq_range = (freq_ghz * 0.8, freq_ghz * 1.2)  # ±20% bandwidth

    # Extract material constraints
    substrate_er = constraints.get("substrate_er", 4.4)

    # Map substrate properties to density guidance
    if substrate_er < 2.5:
        density = 0.3  # Low dielectric - sparse patterns
    elif substrate_er > 10:
        density = 0.8  # High dielectric - dense patterns
    else:
        density = 0.5  # Medium dielectric - balanced

    # Create guidance object
    guidance = GenerationGuidance(
        pattern_type=pattern_type,
        density=density,
        frequency_band=freq_range,
        fabrication_constraints={
            "min_feature_size_um": constraints.get("min_feature_um", 50),
            "aspect_ratio_max": 10,
            "etching_tolerance_um": 5
        }
    )

    return guidance

def update_guidance_from_feedback(current_guidance: GenerationGuidance,
                                feedback: str,
                                performance_metrics: Dict) -> GenerationGuidance:
    """Update guidance based on user feedback"""

    # Parse feedback keywords
    feedback_lower = feedback.lower()

    # Copy current guidance
    new_guidance = GenerationGuidance(**current_guidance.__dict__)

    # Adjust density based on feedback
    if "more dense" in feedback_lower or "denser" in feedback_lower:
        new_guidance.density = min(1.0, current_guidance.density + 0.1)
    elif "less dense" in feedback_lower or "sparser" in feedback_lower:
        new_guidance.density = max(0.1, current_guidance.density - 0.1)

    # Adjust size variation
    if "more variation" in feedback_lower or "vary size" in feedback_lower:
        new_guidance.size_variation = min(1.0, current_guidance.size_variation + 0.1)
    elif "uniform" in feedback_lower or "same size" in feedback_lower:
        new_guidance.size_variation = max(0.0, current_guidance.size_variation - 0.1)

    # Adjust pattern type if requested
    pattern_changes = {
        "cross": "cross_dipole",
        "patch": "patch_array",
        "ring": "split_ring_resonator",
        "jerusalem": "jerusalem_cross"
    }

    for keyword, pattern_type in pattern_changes.items():
        if keyword in feedback_lower:
            new_guidance.pattern_type = pattern_type
            break

    return new_guidance
