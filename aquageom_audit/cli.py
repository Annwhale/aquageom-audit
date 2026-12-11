"""
Command-line interface for AquaGeom-Audit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .mesh_audit import compute_lattice_diagnostics, generate_static_lattice
from .trajectory_audit import audit_crw_quantization


def run_self_test() -> int:
    crw = audit_crw_quantization(n_tracks=40, ds_bl=0.15, seed=20261202)
    m4_polys, m4_adj = generate_static_lattice("M4_Perturbed_Hex", param=0.08, n_sites=196, seed=20261202)
    m4_diag = compute_lattice_diagnostics(m4_polys, m4_adj, vertex_tol=1e-4)
    m5_polys, m5_adj = generate_static_lattice("M5_Cumulative_Drift", param=6.0, n_sites=196, seed=20261202)
    m5_diag = compute_lattice_diagnostics(m5_polys, m5_adj, vertex_tol=1e-4)

    print(f"AquaGeom-Audit v{__version__} offline self-test:")
    print(f"  CRW grid aliasing: raw={crw['raw_grid_aligned_frac']:.3f} -> 0.15 BL={crw['resampled_grid_aligned_frac']:.3f}")
    print(f"  M4 local hex: r_vtx={m4_diag['shared_vertex_r_vtx']:.3f}, I_ang={m4_diag['morans_i_ang']:.3f}, I_area={m4_diag['morans_i_area']:.3f}")
    print(f"  M5 cum drift: r_vtx={m5_diag['shared_vertex_r_vtx']:.3f}, I_ang={m5_diag['morans_i_ang']:.3f}, I_area={m5_diag['morans_i_area']:.3f}")
    assert crw["resampled_grid_aligned_frac"] < crw["raw_grid_aligned_frac"] * 0.2
    assert -0.55 <= m4_diag["shared_vertex_r_vtx"] <= -0.45
    assert m5_diag["morans_i_ang"] > m4_diag["morans_i_ang"]
    print("SELF-TEST PASSED.")
    return 0


def print_derived_summary(derived_dir: Path) -> int:
    required = {
        "Benchmark I (Brackish)": derived_dir / "layer2_brackish_summary.json",
        "Benchmark II (Nanquan)": derived_dir / "phase2b_nanquan_summary.json",
        "Benchmark III (Benthic + Crayfish)": derived_dir / "phase2c_burrow_longitudinal_summary.json",
        "Benchmark IVa (Static Nulls)": derived_dir / "layer1_null_model_results.json",
        "Benchmark IVb (Paleodictyon 3D)": derived_dir / "phase2a_paleodictyon_3d_metrics.json",
    }
    print(f"AquaGeom-Audit v{__version__} Benchmark Derived Summary Check ({derived_dir}):")
    for label, p in required.items():
        if not p.exists():
            print(f"  [MISSING] {label}: {p}", file=sys.stderr)
            return 2
        data = json.loads(p.read_text(encoding="utf-8"))
        print(f"  [OK] {label}: {p.name} ({len(data)} top-level keys)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aquageom-audit", description="AquaGeom-Audit CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("self-test", help="Run fast synthetic identifiability invariant self-test")
    p_sum = sub.add_parser("summary", help="Verify derived benchmark artifact summaries")
    p_sum.add_argument("--derived-dir", type=Path, required=True, help="Path to data/derived directory")

    args = parser.parse_args(argv)
    if args.cmd == "self-test":
        return run_self_test()
    if args.cmd == "summary":
        return print_derived_summary(args.derived_dir)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
