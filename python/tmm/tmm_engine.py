"""
Absorbed TMM optimization engine.

This is the numerical backend lifted from the standalone THzSensing tool and
trimmed down so MetaClaw can call it as a library. The public contract here is:

1. Accept a validated `OptimizationConfig`.
2. Solve for layer infill/thickness values with SciPy.
3. Return broadband S-parameter traces plus saved artifacts on disk.

The rest of MetaClaw talks to this module only through `TMMOptimizer`.
"""

from __future__ import annotations

from datetime import datetime
import os
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, NonlinearConstraint, minimize

try:  # Package import.
    from .config import OptimizationConfig
except ImportError:  # Direct-script compatibility for historical callers.
    from config import OptimizationConfig


def calculate_interface(n1x, n2x, n1y, n2y):
    """Compute the 4x4 transfer matrix for a layer interface."""

    rx = (n2x - n1x) / (n2x + n1x)
    ry = (n2y - n1y) / (n2y + n1y)
    tx = 2 * n2x / (n1x + n2x)
    ty = 2 * n2y / (n1y + n2y)

    block_x = np.array([[1, rx], [rx, 1]], dtype=complex) / tx
    block_y = np.array([[1, ry], [ry, 1]], dtype=complex) / ty
    return np.kron(block_x, np.array([[1, 0], [0, 0]])) + np.kron(
        block_y, np.array([[0, 0], [0, 1]])
    )


def calculate_delay_oblique(k0, thickness, ex, ey):
    """Compute propagation delay through a single anisotropic layer."""

    phi0 = k0 * thickness
    phix = phi0 * np.sqrt(ex)
    phiy = phi0 * np.sqrt(ey)

    phase_x = np.array([[np.exp(1j * phix), 0], [0, np.exp(-1j * phix)]], dtype=complex)
    phase_y = np.array([[np.exp(1j * phiy), 0], [0, np.exp(-1j * phiy)]], dtype=complex)
    return np.kron(phase_x, np.array([[1, 0], [0, 0]])) + np.kron(
        phase_y, np.array([[0, 0], [0, 1]])
    )


def calculate_effective_permittivities(
    void_permittivity: complex,
    material_permittivity: complex,
    material_fill_fraction: float,
) -> Tuple[complex, complex]:
    """Apply the reviewed parallel/series laminate mixing rule.

    The fill fraction is explicitly the material fraction: zero selects the
    void/background endpoint and one selects the solid/material endpoint.
    Historical x/y calibration factors are deliberately not inferred here;
    configuration validation rejects them unless both are neutral.
    """

    fraction = float(material_fill_fraction)
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("material_fill_fraction must be finite and between 0 and 1")
    void_fraction = 1.0 - fraction
    e_void = complex(void_permittivity)
    e_material = complex(material_permittivity)
    if not np.isfinite(e_void) or not np.isfinite(e_material) or e_void == 0 or e_material == 0:
        raise ValueError("dielectric endpoints must be finite and nonzero")
    epsilon_x = void_fraction * e_void + fraction * e_material
    epsilon_y = 1.0 / (void_fraction / e_void + fraction / e_material)
    if not np.isfinite(epsilon_x) or not np.isfinite(epsilon_y):
        raise FloatingPointError("effective dielectric mixing produced a non-finite value")
    return epsilon_x, epsilon_y


class TMMOptimizer:
    """Run TMM optimization and expose the resulting traces."""

    def __init__(self, config: OptimizationConfig, output_folder: str):
        config.validate()
        self.config = config
        self.output_folder = output_folder
        self.nu0 = 120 * np.pi
        self.frequencies: Optional[np.ndarray] = None
        self.wavelengths: Optional[np.ndarray] = None
        self.last_optimize_warning: Optional[str] = None
        self._initialize_frequencies()

    def _initialize_frequencies(self) -> None:
        params = self.config.global_params
        self.frequencies = np.arange(
            params.freq_start,
            params.freq_stop + params.freq_step / 2,
            params.freq_step,
        )
        self.wavelengths = 299792458.0 / self.frequencies

    def _get_output_permittivity(self) -> complex:
        params = self.config.global_params
        if params.output_dielectric is not None:
            selected_id = params.output_layer_id
            if selected_id is None:
                return complex(float(params.output_dielectric))
            selected = next(
                (layer for layer in self.config.layers.layers if layer.layer_id == selected_id),
                None,
            )
            if selected is None:
                return complex(float(params.output_dielectric))
            tan_d = getattr(selected.material, "loss_tangent", 0.0) or 0.0
            return float(params.output_dielectric) * (1 - 1j * tan_d)

        if not self.config.layers.layers:
            return complex(1.0)

        selected_id = params.output_layer_id
        selected = next(
            (layer for layer in self.config.layers.layers if layer.layer_id == selected_id),
            None,
        )
        if selected is None:
            selected = self.config.layers.layers[-1]
        tan_d = getattr(selected.material, "loss_tangent", 0.0) or 0.0
        return float(selected.material.e2) * (1 - 1j * tan_d)

    def _unpack_variables(self, x_opt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Expand the optimizer vector back into one infill/thickness per layer."""

        layers_cfg = self.config.layers
        total_layers = layers_cfg.get_num_layers()
        infill_all = np.zeros(total_layers)
        thickness_all = np.zeros(total_layers)

        opt_layers = [layer for layer in layers_cfg.layers if not layer.is_fixed]
        optimized_count = len(opt_layers)
        cursor = 0

        for index, layer in enumerate(layers_cfg.layers):
            if layer.is_fixed:
                infill_all[index] = layer.fixed_infill
                thickness_all[index] = layer.fixed_thickness
                continue

            infill_all[index] = x_opt[cursor]
            thickness_all[index] = x_opt[optimized_count + cursor] if optimized_count > 1 and cursor < optimized_count - 1 else 0
            cursor += 1

        if optimized_count > 0:
            spacer_count = (1 if layers_cfg.leading_spacer else 0) + sum(
                1 for layer in layers_cfg.layers if layer.trailing_spacer
            )
            spacer_total = layers_cfg.spacer_thickness * spacer_count
            explicit_opt_thickness = sum(
                thickness_all[index]
                for index, layer in enumerate(layers_cfg.layers)
                if not layer.is_fixed and layer != opt_layers[-1]
            )
            last_index = next(
                index for index, layer in enumerate(layers_cfg.layers) if layer == opt_layers[-1]
            )
            thickness_all[last_index] = (
                self.config.global_params.total_max_thickness - spacer_total - explicit_opt_thickness
            )

        return infill_all, thickness_all

    def _compute_transfer_matrix(
        self,
        k0: float,
        layer_thicknesses: np.ndarray,
        ex_all: np.ndarray,
        ey_all: np.ndarray,
    ) -> np.ndarray:
        """Assemble the full transfer matrix across the configured stack."""

        layers_cfg = self.config.layers
        params = self.config.global_params
        output_eps = self._get_output_permittivity()

        spacer_tan_d = float(getattr(layers_cfg, "spacer_loss_tangent", 0.0) or 0.0)
        spacer_ex = layers_cfg.spacer_e_x * (1 - 1j * spacer_tan_d)
        spacer_ey = layers_cfg.spacer_e_y * (1 - 1j * spacer_tan_d)

        current_nx = self.nu0 / np.sqrt(complex(params.input_dielectric)) / np.cos(
            np.radians(params.theta_in)
        )
        current_ny = self.nu0 / np.sqrt(complex(params.input_dielectric)) * np.cos(
            np.radians(params.theta_in)
        )
        total_matrix = np.eye(4, dtype=complex)

        if layers_cfg.leading_spacer:
            spacer_nx = self.nu0 / np.sqrt(spacer_ex)
            spacer_ny = self.nu0 / np.sqrt(spacer_ey)
            total_matrix = total_matrix @ calculate_interface(current_nx, spacer_nx, current_ny, spacer_ny)
            total_matrix = total_matrix @ calculate_delay_oblique(
                k0, layers_cfg.spacer_thickness, spacer_ex, spacer_ey
            )
            current_nx, current_ny = spacer_nx, spacer_ny

        for index, layer in enumerate(layers_cfg.layers):
            layer_nx = self.nu0 / np.sqrt(ex_all[index])
            layer_ny = self.nu0 / np.sqrt(ey_all[index])
            total_matrix = total_matrix @ calculate_interface(current_nx, layer_nx, current_ny, layer_ny)
            total_matrix = total_matrix @ calculate_delay_oblique(
                k0, layer_thicknesses[index], ex_all[index], ey_all[index]
            )
            current_nx, current_ny = layer_nx, layer_ny

            if layer.trailing_spacer:
                spacer_nx = self.nu0 / np.sqrt(spacer_ex)
                spacer_ny = self.nu0 / np.sqrt(spacer_ey)
                total_matrix = total_matrix @ calculate_interface(current_nx, spacer_nx, current_ny, spacer_ny)
                total_matrix = total_matrix @ calculate_delay_oblique(
                    k0, layers_cfg.spacer_thickness, spacer_ex, spacer_ey
                )
                current_nx, current_ny = spacer_nx, spacer_ny

        output_nx = self.nu0 / np.sqrt(output_eps) / np.cos(np.radians(params.theta_out))
        output_ny = self.nu0 / np.sqrt(output_eps) * np.cos(np.radians(params.theta_out))
        return total_matrix @ calculate_interface(current_nx, output_nx, current_ny, output_ny)

    def compute_s_parameters(self, x_opt: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute full-band S-parameter traces for a candidate design vector."""

        if self.frequencies is None or self.wavelengths is None:
            raise RuntimeError("Frequencies are not initialized.")

        layers_cfg = self.config.layers
        params = self.config.global_params
        layer_count = layers_cfg.get_num_layers()
        infill_all, thickness_all = self._unpack_variables(x_opt)

        s11_all = np.zeros(len(self.frequencies), dtype=complex)
        s21_all = np.zeros(len(self.frequencies), dtype=complex)
        s12_all = np.zeros(len(self.frequencies), dtype=complex)
        s22_all = np.zeros(len(self.frequencies), dtype=complex)

        ex_all = np.zeros(layer_count, dtype=complex)
        ey_all = np.zeros(layer_count, dtype=complex)
        for index, layer in enumerate(layers_cfg.layers):
            tan_d = getattr(layer.material, "loss_tangent", 0.0) or 0.0
            material_fill_fraction = float(infill_all[index])
            e_air = complex(layer.material.e1)
            e_host = layer.material.e2 * (1 - 1j * tan_d)
            ex_all[index], ey_all[index] = calculate_effective_permittivities(
                e_air,
                e_host,
                material_fill_fraction,
            )

        for freq_index, frequency in enumerate(self.frequencies):
            k0 = 2 * np.pi / self.wavelengths[freq_index]
            matrix = self._compute_transfer_matrix(k0, thickness_all, ex_all, ey_all)
            if not np.all(np.isfinite(matrix)):
                raise FloatingPointError(
                    f"Transfer matrix is non-finite at {frequency / 1e9:.9g} GHz"
                )

            denominator = np.vstack(
                [
                    np.hstack([np.zeros((2, 2)), matrix[:2, :2]]),
                    np.hstack([-np.eye(2), matrix[2:, :2]]),
                ]
            )
            numerator = np.vstack(
                [
                    np.hstack([np.eye(2), -matrix[:2, 2:]]),
                    np.hstack([np.zeros((2, 2)), -matrix[2:, 2:]]),
                ]
            )

            try:
                condition_number = float(np.linalg.cond(denominator))
                if not np.isfinite(condition_number) or condition_number > 1e14:
                    raise np.linalg.LinAlgError(
                        f"ill-conditioned transfer system (condition={condition_number:.6g})"
                    )
                s_matrix = np.linalg.solve(denominator, numerator)
            except np.linalg.LinAlgError as exc:
                raise FloatingPointError(
                    f"Transfer system is singular at {frequency / 1e9:.9g} GHz: {exc}"
                ) from exc
            if not np.all(np.isfinite(s_matrix)):
                raise FloatingPointError(
                    f"S-parameter matrix is non-finite at {frequency / 1e9:.9g} GHz"
                )

            s11_all[freq_index] = s_matrix[0, 0]
            s21_all[freq_index] = s_matrix[2, 0]
            s12_all[freq_index] = s_matrix[0, 2]
            s22_all[freq_index] = s_matrix[2, 2]

        output_eps = self._get_output_permittivity()
        eta_in = self.nu0 / np.sqrt(complex(params.input_dielectric)) / np.cos(np.radians(params.theta_in))
        eta_out = self.nu0 / np.sqrt(output_eps) / np.cos(np.radians(params.theta_out))
        s21_all *= np.sqrt(eta_in / eta_out)
        s12_all *= np.sqrt(eta_out / eta_in)

        for name, values in (
            ("S11", s11_all),
            ("S21", s21_all),
            ("S12", s12_all),
            ("S22", s22_all),
        ):
            if values.shape != self.frequencies.shape or not np.all(np.isfinite(values)):
                raise FloatingPointError(
                    f"{name} trace is incomplete or non-finite after transfer-matrix evaluation"
                )

        return {
            "S11": s11_all,
            "S21": s21_all,
            "S12": s12_all,
            "S22": s22_all,
            "frequencies": self.frequencies,
        }

    def _cost_at_index(
        self,
        s_params: Dict[str, np.ndarray],
        freq_index: int,
    ) -> float:
        """Compute the scalar optimization cost at one frequency sample."""

        params = self.config.global_params
        s11 = s_params["S11"][freq_index]
        s21 = s_params["S21"][freq_index]
        s12 = s_params["S12"][freq_index]
        s22 = s_params["S22"][freq_index]

        cost = 0.0
        if params.optimize_S11:
            cost += np.abs(s11)
        if params.optimize_S22:
            cost += np.abs(s22)
        if params.optimize_S21:
            cost += np.abs(np.abs(s21) - 1.0)
        if params.optimize_S12:
            cost += np.abs(np.abs(s12) - 1.0)
        return float(np.real(cost))

    def compute_cost(self, x_opt: np.ndarray) -> float:
        """Evaluate the configured single-point or broadband optimization cost."""

        try:
            s_params = self.compute_s_parameters(x_opt)
        except Exception:
            return 1e10

        params = self.config.global_params
        if params.optimize_bandwidth:
            return float(
                np.mean(
                    [self._cost_at_index(s_params, index) for index in range(len(self.frequencies))]
                )
            )
        return self._cost_at_index(s_params, params.target_freq_idx)

    def _compute_thickness_budget(self) -> Dict[str, float | bool]:
        """Pre-flight check for spacer overhead versus available thickness budget."""

        layers_cfg = self.config.layers
        params = self.config.global_params
        spacer_count = (1 if layers_cfg.leading_spacer else 0) + sum(
            1 for layer in layers_cfg.layers if layer.trailing_spacer
        )
        spacer_total = layers_cfg.spacer_thickness * spacer_count
        opt_layers = [layer for layer in layers_cfg.layers if not layer.is_fixed]
        opt_min_total = sum(layer.thickness_min for layer in opt_layers)
        remaining = params.total_max_thickness - spacer_total

        return {
            "spacer_total": spacer_total,
            "opt_min_total": opt_min_total,
            "remaining": remaining,
            "feasible": remaining >= opt_min_total,
        }

    def _candidate_is_feasible(self, x_opt: np.ndarray, tolerance: float = 1e-9) -> bool:
        """Check whether a candidate respects the configured infill/thickness bounds."""

        try:
            infill_all, thickness_all = self._unpack_variables(x_opt)
        except Exception:
            return False

        if not np.all(np.isfinite(infill_all)) or not np.all(np.isfinite(thickness_all)):
            return False

        for index, layer in enumerate(self.config.layers.layers):
            infill = float(infill_all[index])
            thickness = float(thickness_all[index])
            if layer.is_fixed:
                if abs(infill - float(layer.fixed_infill)) > tolerance:
                    return False
                if abs(thickness - float(layer.fixed_thickness)) > tolerance:
                    return False
                continue

            if infill < float(layer.infill_min) - tolerance or infill > float(layer.infill_max) + tolerance:
                return False
            if thickness < float(layer.thickness_min) - tolerance or thickness > float(layer.thickness_max) + tolerance:
                return False

        return True

    def optimize(
        self,
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Run the SciPy optimization using the configured solver."""

        layers_cfg = self.config.layers
        params = self.config.global_params
        opt_layers = [layer for layer in layers_cfg.layers if not layer.is_fixed]
        optimized_count = len(opt_layers)

        if optimized_count == 0:
            x0 = np.array([])
            return x0, self.compute_cost(x0)

        budget = self._compute_thickness_budget()
        if not bool(budget["feasible"]):
            raise ValueError(
                "Configuration infeasible: spacer overhead plus minimum optimized layer "
                "thickness exceeds total_max_thickness."
            )

        initial_thicknesses = (
            np.array([(layer.thickness_min + layer.thickness_max) / 2 for layer in opt_layers[:-1]])
            if optimized_count > 1
            else np.array([])
        )
        x0 = np.concatenate([0.3 * np.ones(optimized_count), initial_thicknesses])
        lower_bounds = np.concatenate(
            [
                np.array([layer.infill_min for layer in opt_layers]),
                np.array([layer.thickness_min for layer in opt_layers[:-1]]) if optimized_count > 1 else np.array([]),
            ]
        )
        upper_bounds = np.concatenate(
            [
                np.array([layer.infill_max for layer in opt_layers]),
                np.array([layer.thickness_max for layer in opt_layers[:-1]]) if optimized_count > 1 else np.array([]),
            ]
        )
        x0 = np.clip(x0, lower_bounds, upper_bounds)
        best_x = np.array(x0, dtype=float, copy=True)
        best_cost = float(self.compute_cost(best_x))
        best_is_feasible = self._candidate_is_feasible(best_x)

        constraints: List[object] = []
        if optimized_count > 1:
            last_min = opt_layers[-1].thickness_min

            def thickness_constraint(x: np.ndarray) -> float:
                explicit_thickness = np.sum(x[optimized_count : 2 * optimized_count - 1])
                return params.total_max_thickness - self._compute_thickness_budget()["spacer_total"] - explicit_thickness - last_min

            if params.solver.lower() == "slsqp":
                constraints.append({"type": "ineq", "fun": thickness_constraint})
            else:
                constraints.append(
                    NonlinearConstraint(thickness_constraint, 0.0, np.inf, keep_feasible=True)
                )

        iteration = {"count": 0}

        def remember_best(candidate: np.ndarray, cost: Optional[float] = None) -> None:
            nonlocal best_x, best_cost, best_is_feasible
            try:
                candidate_array = np.array(candidate, dtype=float, copy=True)
            except Exception:
                return
            if candidate_array.size != x0.size or not np.all(np.isfinite(candidate_array)):
                return
            candidate_is_feasible = self._candidate_is_feasible(candidate_array)
            if not candidate_is_feasible:
                return
            candidate_cost = float(cost) if cost is not None else float(self.compute_cost(candidate_array))
            if not np.isfinite(candidate_cost):
                return
            if not best_is_feasible or not np.isfinite(best_cost) or candidate_cost < best_cost:
                best_x = candidate_array
                best_cost = candidate_cost
                best_is_feasible = True

        def callback(xk, *args) -> None:
            iteration["count"] += 1
            current_cost = float(self.compute_cost(xk))
            remember_best(xk, current_cost)
            if progress_callback is not None:
                progress_callback(iteration["count"], params.max_iterations, current_cost)

        if params.solver.lower() == "slsqp":
            result = minimize(
                self.compute_cost,
                x0,
                method="SLSQP",
                bounds=list(zip(lower_bounds, upper_bounds)),
                constraints=constraints,
                callback=callback,
                options={"maxiter": params.max_iterations, "ftol": params.tolerance, "disp": False},
            )
        else:
            result = minimize(
                self.compute_cost,
                x0,
                method="trust-constr",
                bounds=Bounds(lower_bounds, upper_bounds),
                constraints=constraints,
                callback=callback,
                tol=params.tolerance,
                options={
                    "maxiter": params.max_iterations,
                    "gtol": params.optimality_tolerance,
                    "xtol": params.step_tolerance,
                    "barrier_tol": params.constraint_tolerance,
                    "verbose": 0,
                },
            )

        if getattr(result, "x", None) is not None:
            remember_best(np.asarray(result.x), getattr(result, "fun", None))

        if not result.success:
            message = str(result.message)
            lowered = message.lower()
            exhausted = (
                "maximum number of function evaluations" in lowered
                or "maximum number of iterations" in lowered
            )
            if exhausted and best_is_feasible and np.all(np.isfinite(best_x)) and np.isfinite(best_cost):
                self.last_optimize_warning = (
                    "SciPy hit its evaluation limit. The best feasible candidate was retained "
                    f"as non-converged evidence only (cost={best_cost:.6f})."
                )
                return best_x, best_cost
            raise RuntimeError(f"TMM optimization failed: {result.message}")

        self.last_optimize_warning = None
        return result.x, float(result.fun)

    def save_results(self, x_opt: np.ndarray, fval: float) -> None:
        """Persist the full optimization output set into the run directory."""

        os.makedirs(self.output_folder, exist_ok=True)
        np.save(os.path.join(self.output_folder, "x_opt.npy"), x_opt)
        np.save(os.path.join(self.output_folder, "fval.npy"), np.array([fval], dtype=float))
        self.config.save_yaml(os.path.join(self.output_folder, "config.yaml"))

        s_params = self.compute_s_parameters(x_opt)
        np.save(
            os.path.join(self.output_folder, "S11_mag_db.npy"),
            20 * np.log10(np.abs(s_params["S11"]) + 1e-30),
        )
        np.save(
            os.path.join(self.output_folder, "S21_mag.npy"),
            np.abs(s_params["S21"]),
        )
        np.save(
            os.path.join(self.output_folder, "S12_mag.npy"),
            np.abs(s_params["S12"]),
        )
        np.save(
            os.path.join(self.output_folder, "S22_mag_db.npy"),
            20 * np.log10(np.abs(s_params["S22"]) + 1e-30),
        )
        np.save(
            os.path.join(self.output_folder, "S21_phase_deg.npy"),
            np.angle(s_params["S21"]) * 180 / np.pi,
        )
        np.save(
            os.path.join(self.output_folder, "S12_phase_deg.npy"),
            np.angle(s_params["S12"]) * 180 / np.pi,
        )
        np.save(
            os.path.join(self.output_folder, "frequencies_ghz.npy"),
            s_params["frequencies"] / 1e9,
        )


def run_optimization(config: OptimizationConfig) -> Tuple[np.ndarray, float, str]:
    """Convenience helper used by tests and one-shot scripts."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = os.path.join(os.path.dirname(__file__), "results", timestamp)
    optimizer = TMMOptimizer(config, output_folder)
    x_opt, fval = optimizer.optimize()
    optimizer.save_results(x_opt, fval)
    return x_opt, fval, output_folder
