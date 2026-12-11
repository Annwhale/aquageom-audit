"""
AquaGeom-Audit: Open-source computational auditing toolkit for non-visual
aquatic monitoring across discretization, optical distortion, benthic stress
plasticity, and static lattice equifinality.
"""

__version__ = "1.0.0"

from .trajectory_audit import (
    SPATIAL_FEATURE_COLS,
    FULL_FEATURE_COLS,
    resample_arc_length_bl,
    compute_turning_angles,
    extract_track_kinematics,
    audit_crw_quantization,
    audit_clip_grouped_cv,
)
from .calibration_audit import (
    apply_underwater_homography,
    calibrate_planar_checkerboard,
    audit_optical_distortion_shift,
)
from .benthic_audit import (
    bh_fdr,
    cliffs_delta,
    paired_wilcoxon_with_rb,
    audit_longitudinal_plasticity,
    audit_loeo_transfer,
)
from .mesh_audit import (
    polygon_geometry,
    morans_i,
    generate_static_lattice,
    compute_lattice_diagnostics,
    compute_hessian_ridge_response,
)

__all__ = [
    "__version__",
    "SPATIAL_FEATURE_COLS",
    "FULL_FEATURE_COLS",
    "resample_arc_length_bl",
    "compute_turning_angles",
    "extract_track_kinematics",
    "audit_crw_quantization",
    "audit_clip_grouped_cv",
    "apply_underwater_homography",
    "calibrate_planar_checkerboard",
    "audit_optical_distortion_shift",
    "bh_fdr",
    "cliffs_delta",
    "paired_wilcoxon_with_rb",
    "audit_longitudinal_plasticity",
    "audit_loeo_transfer",
    "polygon_geometry",
    "morans_i",
    "generate_static_lattice",
    "compute_lattice_diagnostics",
    "compute_hessian_ridge_response",
]
