"""Outputs: PNG collision/clearance heatmap, interactive HTML explorer + 3D WebGL visualizer, CSV, and JSON."""

from __future__ import annotations

import base64
import csv
import json
import math
import threading
import weakref
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from .collision import GroupName, RobotModel, SweepResult
from .config import (
    UnitsConfig,
    default_unit_for_kind,
    joint_to_si,
    meters_to_length,
    si_to_joint,
)
from .kinematics import TwoDofKinematics


def _compute_safe_theta_intervals(
    x_vals: np.ndarray,
    theta_vals: np.ndarray,
    unsafe_grid: np.ndarray,
) -> list[dict[str, Any]]:
    """For each elevator height x, compute contiguous safe theta intervals."""
    rows: list[dict[str, Any]] = []
    if len(theta_vals) == 0:
        return [{"x": float(x), "safe_theta_intervals": []} for x in x_vals]
    padded = np.zeros((len(x_vals), len(theta_vals) + 2), dtype=bool)
    padded[:, 1:-1] = ~unsafe_grid
    theta_list = [float(t) for t in theta_vals]
    for ix, x in enumerate(x_vals):
        rp = padded[ix]
        starts = np.flatnonzero((~rp[:-1]) & rp[1:])
        ends = np.flatnonzero(rp[:-1] & (~rp[1:])) - 1
        intervals = [[theta_list[s], theta_list[e]] for s, e in zip(starts.tolist(), ends.tolist())]
        rows.append({"x": float(x), "safe_theta_intervals": intervals})
    return rows


def _resolve_axis_meta(
    units: UnitsConfig, kinematics: TwoDofKinematics | None
) -> dict[str, str]:
    j1_kind = kinematics.joint1.kind if kinematics is not None else "prismatic"
    j2_kind = kinematics.joint2.kind if kinematics is not None else "revolute"
    u1 = default_unit_for_kind(j1_kind, units.x)
    u2 = default_unit_for_kind(j2_kind, units.theta)
    l1 = (
        kinematics.joint1.name
        if (kinematics is not None and kinematics.joint1.name)
        else ("Elevator Height x" if j1_kind == "prismatic" else "Joint 1 Angle")
    )
    l2 = (
        kinematics.joint2.name
        if (kinematics is not None and kinematics.joint2.name)
        else ("Arm Angle θ" if j2_kind == "revolute" else "Joint 2 Position")
    )
    topo = kinematics.topology if kinematics is not None else "serial"
    return {
        "q1_label": l1,
        "q2_label": l2,
        "q1_unit": u1,
        "q2_unit": u2,
        "q1_kind": j1_kind,
        "q2_kind": j2_kind,
        "topology": topo,
    }


def _convert_result_to_user_units(
    result: SweepResult,
    units: UnitsConfig,
    kinematics: TwoDofKinematics | None = None,
) -> dict[str, Any]:
    meta = _resolve_axis_meta(units, kinematics)
    xs = np.array(
        [si_to_joint(v, meta["q1_unit"], meta["q1_kind"]) for v in result.x_values_m],
        dtype=np.float64,
    )
    thetas = np.array(
        [si_to_joint(v, meta["q2_unit"], meta["q2_kind"]) for v in result.theta_values_rad],
        dtype=np.float64,
    )
    clearance = (
        np.where(
            np.isnan(result.clearance_grid_m),
            np.nan,
            result.clearance_grid_m * meters_to_length(1.0, units.clearance),
        )
        if result.clearance_grid_m is not None
        else None
    )
    margin = meters_to_length(result.clearance_margin_m, units.clearance)
    return {
        "xs": xs,
        "thetas": thetas,
        "clearance": clearance,
        "margin": margin,
        "meta": meta,
    }


def _cluster_decimate(
    verts: np.ndarray, faces: np.ndarray, voxel: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fast pure-NumPy Rossignac-Borrel grid vertex clustering preserving concave silhouettes."""
    if len(faces) == 0 or len(verts) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    q = np.floor(verts / voxel).astype(np.int64)
    qs = q - q.min(axis=0)
    qmax = qs.max(axis=0)
    if int(qmax[0]) <= 0x1FFFFF and int(qmax[1]) <= 0x1FFFFF and int(qmax[2]) <= 0x1FFFFF:
        keys = (qs[:, 0] << 42) | (qs[:, 1] << 21) | qs[:, 2]
        _, inv = np.unique(keys, return_inverse=True)
        n_uniq = int(inv.max()) + 1
    else:
        uniq, inv = np.unique(q, axis=0, return_inverse=True)
        n_uniq = len(uniq)

    counts = np.bincount(inv, minlength=n_uniq)
    new_v = np.empty((n_uniq, 3), dtype=np.float64)
    new_v[:, 0] = np.bincount(inv, weights=verts[:, 0], minlength=n_uniq)
    new_v[:, 1] = np.bincount(inv, weights=verts[:, 1], minlength=n_uniq)
    new_v[:, 2] = np.bincount(inv, weights=verts[:, 2], minlength=n_uniq)
    new_v /= counts[:, None]

    nf = inv[faces]
    keep = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 2] != nf[:, 0])
    nf = nf[keep]
    if len(nf) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    s = np.sort(nf, axis=1)
    if n_uniq <= 0x1FFFFF:
        fkeys = (
            (s[:, 0].astype(np.int64) << 42)
            | (s[:, 1].astype(np.int64) << 21)
            | s[:, 2].astype(np.int64)
        )
        _, uidx = np.unique(fkeys, return_index=True)
    else:
        _, uidx = np.unique(s, axis=0, return_index=True)
    nf = nf[uidx]
    return new_v.astype(np.float32), nf.astype(np.int32)


_BASE_DECIMATE_LOCK = threading.Lock()
_BASE_DECIMATE_CACHE: weakref.WeakKeyDictionary[
    Any, dict[float, tuple[np.ndarray, np.ndarray]]
] = weakref.WeakKeyDictionary()


def _decimate_cached_mesh(mesh: Any, vox: float) -> tuple[np.ndarray, np.ndarray]:
    """Return cached `(verts_f32, faces_i32)` decimation for `mesh` at voxel size `vox`."""
    key_vox = round(float(vox), 6)
    with _BASE_DECIMATE_LOCK:
        per_mesh = _BASE_DECIMATE_CACHE.get(mesh)
        if per_mesh is not None and key_vox in per_mesh:
            return per_mesh[key_vox]

    verts = np.asarray(mesh.vertices.view(np.ndarray), dtype=np.float32)
    faces = np.asarray(mesh.faces.view(np.ndarray), dtype=np.int32)
    if len(faces) > 80:
        verts, faces = _cluster_decimate(verts, faces, key_vox)

    with _BASE_DECIMATE_LOCK:
        per_mesh = _BASE_DECIMATE_CACHE.get(mesh)
        if per_mesh is None:
            per_mesh = {}
            _BASE_DECIMATE_CACHE[mesh] = per_mesh
        per_mesh[key_vox] = (verts, faces)
    return verts, faces


def _matches_ignore(name: str, patterns: list[str]) -> bool:
    low = name.lower()
    for pat in patterns:
        p = pat.lower()
        if fnmatch(low, p) or p in low:
            return True
    return False


def build_visualizer_payload(
    model: RobotModel,
    units: UnitsConfig,
    *,
    ignore_parts: list[str] | None = None,
) -> dict[str, Any]:
    """Pack decimated 3D robot geometry + kinematics into a compact JSON/base64 payload for WebGL."""
    ign = list(ignore_parts or [])
    voxel_by_group: dict[GroupName, float] = {
        "static": 0.018,
        "elevator": 0.014,
        "arm": 0.010,
    }

    groups_out: dict[str, Any] = {}
    all_mins: list[np.ndarray] = []
    all_maxs: list[np.ndarray] = []

    used_names: set[str] = set()
    parts_by_group: dict[GroupName, list[tuple[str, Any]]] = {
        "static": [],
        "elevator": [],
        "arm": [],
    }
    for part in model.parts:
        src_mesh = part.base_mesh if part.base_mesh is not None else part.mesh
        if len(src_mesh.faces) == 0 or len(src_mesh.vertices) == 0:
            continue
        if ign and _matches_ignore(part.name, ign):
            continue
        uname = part.name
        suf = 2
        while uname in used_names:
            uname = f"{part.name} #{suf}"
            suf += 1
        used_names.add(uname)
        parts_by_group[part.group].append((uname, part))

    for group in ("static", "elevator", "arm"):
        vox = voxel_by_group[group]
        v_chunks: list[np.ndarray] = []
        f_chunks: list[np.ndarray] = []
        part_spans: list[list[Any]] = []  # [name, first_tri, tri_count]
        v_offset = 0
        f_offset = 0

        for uname, part in parts_by_group[group]:
            if part.base_mesh is not None and part.base_transform is not None:
                tf = np.asarray(part.base_transform, dtype=np.float32)
                rot = tf[:3, :3]
                det = float(abs(np.linalg.det(rot)))
                scale = float(np.cbrt(det)) if det > 1e-12 else 1.0
                v_loc, faces = _decimate_cached_mesh(part.base_mesh, vox / scale)
                if len(faces) == 0 or len(v_loc) == 0:
                    continue
                verts = (v_loc @ rot.T) + tf[:3, 3]
            else:
                verts, faces = _decimate_cached_mesh(part.mesh, vox)
                if len(faces) == 0 or len(verts) == 0:
                    continue
            v_chunks.append(verts)
            f_chunks.append(faces + v_offset)
            part_spans.append([uname, f_offset, int(len(faces))])
            v_offset += len(verts)
            f_offset += len(faces)

        if not v_chunks:
            groups_out[group] = {
                "v_count": 0,
                "f_count": 0,
                "bbox_min": [0.0, 0.0, 0.0],
                "bbox_max": [0.0, 0.0, 0.0],
                "v_b64": "",
                "f_b64": "",
                "index_type": "u16",
                "parts": [],
            }
            continue

        all_v = np.vstack(v_chunks)
        all_f = np.vstack(f_chunks)
        bmin = all_v.min(axis=0).astype(np.float64)
        bmax = all_v.max(axis=0).astype(np.float64)
        all_mins.append(bmin)
        all_maxs.append(bmax)

        span = np.maximum(bmax - bmin, 1e-6)
        q_v = np.clip(np.round(((all_v - bmin) / span) * 65535.0), 0, 65535).astype("<u2")

        if len(all_v) <= 65535:
            idx_arr = all_f.astype("<u2")
            idx_type = "u16"
        else:
            idx_arr = all_f.astype("<u4")
            idx_type = "u32"

        groups_out[group] = {
            "v_count": int(len(all_v)),
            "f_count": int(len(all_f)),
            "bbox_min": [round(float(c), 5) for c in bmin],
            "bbox_max": [round(float(c), 5) for c in bmax],
            "v_b64": base64.b64encode(q_v.tobytes()).decode("ascii"),
            "f_b64": base64.b64encode(idx_arr.tobytes()).decode("ascii"),
            "index_type": idx_type,
            "parts": part_spans,
        }

    if all_mins:
        scene_min = np.min(np.vstack(all_mins), axis=0)
        scene_max = np.max(np.vstack(all_maxs), axis=0)
    else:
        scene_min = np.array([-0.5, -0.5, 0.0])
        scene_max = np.array([0.5, 0.5, 1.0])

    kin = model.kinematics
    meta = _resolve_axis_meta(units, kin)
    return {
        "scene_min": [round(float(c), 5) for c in scene_min],
        "scene_max": [round(float(c), 5) for c in scene_max],
        "kinematics": {
            "topology": kin.topology,
            "joint1": {
                "name": meta["q1_label"],
                "kind": kin.joint1.kind,
                "axis": [round(float(c), 6) for c in kin.joint1.axis],
                "pivot": [round(float(c), 6) for c in kin.joint1.pivot],
                "initial_si": round(float(kin.joint1.initial_value_si), 6),
                "invert": bool(kin.joint1.invert),
                "to_si": joint_to_si(1.0, meta["q1_unit"], kin.joint1.kind),
            },
            "joint2": {
                "name": meta["q2_label"],
                "kind": kin.joint2.kind,
                "axis": [round(float(c), 6) for c in kin.joint2.axis],
                "pivot": [round(float(c), 6) for c in kin.joint2.pivot],
                "initial_si": round(float(kin.joint2.initial_value_si), 6),
                "invert": bool(kin.joint2.invert),
                "to_si": joint_to_si(1.0, meta["q2_unit"], kin.joint2.kind),
            },
        },
        "groups": groups_out,
    }


def write_csv(
    result: SweepResult,
    units: UnitsConfig,
    path: str | Path,
    *,
    kinematics: TwoDofKinematics | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    conv = _convert_result_to_user_units(result, units, kinematics)
    xs, thetas, clearance, meta = conv["xs"], conv["thetas"], conv["clearance"], conv["meta"]

    x_strs = [f"{float(v):.5f}" for v in xs]
    th_strs = [f"{float(v):.5f}" for v in thetas]
    col_rows = result.collision_grid.astype(int).tolist()
    mviol_rows = result.margin_violation_grid.astype(int).tolist()
    has_clr = clearance is not None
    clr_nan_rows = np.isnan(clearance).tolist() if has_clr else None
    clr_val_rows = clearance.tolist() if has_clr else None
    closest_grid = result.closest_pair_grid
    pair_label_cache: dict[tuple[str, str], str] = {}

    def _fmt_pair(pair: tuple[str, str]) -> str:
        s = pair_label_cache.get(pair)
        if s is None:
            s = f"{pair[0]} <-> {pair[1]}"
            pair_label_cache[pair] = s
        return s

    nt = len(thetas)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                f"{meta['q1_label']} ({meta['q1_unit']})",
                f"{meta['q2_label']} ({meta['q2_unit']})",
                "colliding",
                "margin_violation",
                f"clearance ({units.clearance})",
                "colliding_pairs",
                "closest_pair",
            ]
        )
        for ix, x_s in enumerate(x_strs):
            c_row = col_rows[ix]
            mv_row = mviol_rows[ix]
            p_row = result.colliding_pairs_grid[ix]
            cp_row = closest_grid[ix] if closest_grid is not None else None
            cn_row = clr_nan_rows[ix] if clr_nan_rows is not None else None
            cv_row = clr_val_rows[ix] if clr_val_rows is not None else None
            rows_buf = []
            for it in range(nt):
                clr_str = ""
                if cv_row is not None and not cn_row[it]:  # type: ignore[index]
                    clr_str = f"{cv_row[it]:.5f}"
                plist = p_row[it]
                pairs_str = (
                    "; ".join(_fmt_pair(p) for p in plist)
                    if plist
                    else ""
                )
                cpair = cp_row[it] if cp_row is not None else None
                closest_str = _fmt_pair(cpair) if cpair is not None else ""
                rows_buf.append(
                    (
                        x_s,
                        th_strs[it],
                        c_row[it],
                        mv_row[it],
                        clr_str,
                        pairs_str,
                        closest_str,
                    )
                )
            writer.writerows(rows_buf)
    return out


def build_json_payload(
    result: SweepResult,
    units: UnitsConfig,
    *,
    kinematics: TwoDofKinematics | None = None,
    q1_wrap: bool = False,
    q2_wrap: bool = False,
    q1_excluded: list[list[float]] | None = None,
    q2_excluded: list[list[float]] | None = None,
) -> dict[str, Any]:
    conv = _convert_result_to_user_units(result, units, kinematics)
    xs, thetas, clearance, margin, meta = (
        conv["xs"],
        conv["thetas"],
        conv["clearance"],
        conv["margin"],
        conv["meta"],
    )
    meta = dict(meta)
    meta["q1_step"] = round(float(abs(xs[1] - xs[0])), 6) if len(xs) > 1 else 0.0
    meta["q2_step"] = round(float(abs(thetas[1] - thetas[0])), 6) if len(thetas) > 1 else 0.0
    meta["q1_wrap"] = bool(q1_wrap)
    meta["q2_wrap"] = bool(q2_wrap)
    meta["q1_excluded"] = list(q1_excluded or [])
    meta["q2_excluded"] = list(q2_excluded or [])

    unsafe = result.collision_grid | result.margin_violation_grid

    clearance_list: list[list[float | None]] | None = None
    if clearance is not None:
        rounded = np.round(clearance, 5)
        nan_mask = np.isnan(rounded)
        if not nan_mask.any():
            clearance_list = rounded.tolist()
        else:
            obj = rounded.astype(object)
            obj[nan_mask] = None
            clearance_list = obj.tolist()

    pair_to_id: dict[tuple[str, str], int] = {}
    pair_labels: list[str] = []

    def _intern(pair: tuple[str, str]) -> int:
        idx = pair_to_id.get(pair)
        if idx is None:
            idx = len(pair_labels)
            pair_to_id[pair] = idx
            pair_labels.append(f"{pair[0]} <-> {pair[1]}")
        return idx

    nt = len(thetas)
    colliding_pair_ids: list[list[list[int]]] = [
        [
            [_intern(p) for p in row_p[it]]
            for it in range(nt)
        ]
        for row_p in result.colliding_pairs_grid
    ]
    closest_pair_ids: list[list[int | None]] | None = None
    if result.closest_pair_grid is not None:
        closest_pair_ids = [
            [
                _intern(cp) if cp is not None else None
                for cp in row_cp
            ]
            for row_cp in result.closest_pair_grid
        ]

    top_pairs = [
        {
            "pair": f"{a} <-> {b}",
            "pair_id": _intern((a, b)),
            "count": int(cnt),
            "fraction": round(cnt / max(1, result.total_poses), 4),
        }
        for (a, b), cnt in result.pair_collision_counts.items()
    ]

    return {
        "units": {
            "x": meta["q1_unit"],
            "theta": meta["q2_unit"],
            "clearance": units.clearance,
        },
        "axes": meta,
        "summary": {
            "total_poses": result.total_poses,
            "colliding_poses": result.colliding_poses,
            "margin_violating_poses": result.margin_violating_poses,
            "safe_poses": result.safe_poses,
            "clearance_margin": round(margin, 5),
            "elapsed_seconds": round(result.elapsed_seconds, 3),
            "ignored_always_colliding_pairs": [
                f"{a} <-> {b}" for a, b in result.ignored_always_colliding_pairs
            ],
        },
        "x_values": [round(float(v), 5) for v in xs],
        "theta_values": [round(float(v), 5) for v in thetas],
        "collision_grid": result.collision_grid.astype(int).tolist(),
        "margin_violation_grid": result.margin_violation_grid.astype(int).tolist(),
        "clearance_grid": clearance_list,
        "pair_labels": pair_labels,
        "colliding_pair_ids": colliding_pair_ids,
        "closest_pair_ids": closest_pair_ids,
        "top_colliding_pairs": top_pairs,
        "safe_theta_intervals_by_x": _compute_safe_theta_intervals(xs, thetas, unsafe),
    }


def write_json(
    result: SweepResult,
    units: UnitsConfig,
    path: str | Path,
    *,
    kinematics: TwoDofKinematics | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = build_json_payload(result, units, kinematics=kinematics)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def write_png(
    result: SweepResult,
    units: UnitsConfig,
    path: str | Path,
    *,
    kinematics: TwoDofKinematics | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    conv = _convert_result_to_user_units(result, units, kinematics)
    xs, thetas, clearance, margin, meta = (
        conv["xs"],
        conv["thetas"],
        conv["clearance"],
        conv["margin"],
        conv["meta"],
    )

    fig, ax = plt.subplots(figsize=(10.5, 6.5), dpi=160)

    def _edges(arr: np.ndarray) -> np.ndarray:
        if len(arr) == 1:
            return np.array([arr[0] - 0.5, arr[0] + 0.5])
        mids = 0.5 * (arr[:-1] + arr[1:])
        first = arr[0] - 0.5 * (arr[1] - arr[0])
        last = arr[-1] + 0.5 * (arr[-1] - arr[-2])
        return np.concatenate([[first], mids, [last]])

    th_edges = _edges(thetas)
    x_edges = _edges(xs)

    legend_handles: list[Patch] = []

    if clearance is not None and not np.all(np.isnan(clearance)):
        safe_clr = np.ma.masked_where(
            result.collision_grid | result.margin_violation_grid | np.isnan(clearance),
            clearance,
        )
        cmap = plt.get_cmap("viridis").with_extremes(bad=(0.0, 0.0, 0.0, 0.0))

        vmax = (
            float(np.nanpercentile(clearance[~result.collision_grid], 95))
            if np.any(~result.collision_grid)
            else 1.0
        )
        vmax = max(vmax, margin + 1e-3, 1e-3)
        mesh = ax.pcolormesh(
            th_edges,
            x_edges,
            safe_clr,
            cmap=cmap,
            vmin=max(0.0, margin),
            vmax=vmax,
            shading="flat",
        )
        cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
        cbar.set_label(f"Minimum Clearance ({units.clearance})", fontsize=10)

        ones_grid = None
        if np.any(result.margin_violation_grid):
            ones_grid = np.ones(result.shape, dtype=np.uint8)
            m_overlay = np.ma.masked_where(~result.margin_violation_grid, ones_grid)
            ax.pcolormesh(
                th_edges,
                x_edges,
                m_overlay,
                cmap=ListedColormap(["#f59e0b"]),
                shading="flat",
            )
            legend_handles.append(
                Patch(
                    facecolor="#f59e0b",
                    label=f"Within margin (< {margin:.3g} {units.clearance})",
                )
            )

        if np.any(result.collision_grid):
            if ones_grid is None:
                ones_grid = np.ones(result.shape, dtype=np.uint8)
            c_overlay = np.ma.masked_where(~result.collision_grid, ones_grid)
            ax.pcolormesh(
                th_edges,
                x_edges,
                c_overlay,
                cmap=ListedColormap(["#dc2626"]),
                shading="flat",
            )
            legend_handles.append(Patch(facecolor="#dc2626", label="Collision"))
    else:
        binary = result.collision_grid.astype(int)
        if np.any(result.margin_violation_grid):
            grid_cls = np.where(
                result.collision_grid, 2, np.where(result.margin_violation_grid, 1, 0)
            )
            ax.pcolormesh(
                th_edges,
                x_edges,
                grid_cls,
                cmap=ListedColormap(["#2da44e", "#d4a72c", "#cf222e"]),
                vmin=0,
                vmax=2,
                shading="flat",
            )
            legend_handles = [
                Patch(facecolor="#2da44e", label="Safe"),
                Patch(
                    facecolor="#d4a72c",
                    label=f"Within margin (< {margin:.3g} {units.clearance})",
                ),
                Patch(facecolor="#cf222e", label="Collision"),
            ]
        else:
            ax.pcolormesh(
                th_edges,
                x_edges,
                binary,
                cmap=ListedColormap(["#2da44e", "#cf222e"]),
                vmin=0,
                vmax=1,
                shading="flat",
            )
            legend_handles = [
                Patch(facecolor="#2da44e", label="Safe"),
                Patch(facecolor="#cf222e", label="Collision"),
            ]

    if (
        np.any(result.collision_grid)
        and np.any(~result.collision_grid)
        and len(xs) >= 2
        and len(thetas) >= 2
    ):
        ax.contour(
            thetas,
            xs,
            result.collision_grid.astype(float),
            levels=[0.5],
            colors=["#7f1d1d"],
            linewidths=1.2,
        )

    q1_step = round(float(abs(xs[1] - xs[0])), 4) if len(xs) > 1 else 0.0
    q2_step = round(float(abs(thetas[1] - thetas[0])), 4) if len(thetas) > 1 else 0.0
    ax.set_xlabel(
        f"{meta['q2_label']} ({meta['q2_unit']}, Δ={q2_step:g})",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_ylabel(
        f"{meta['q1_label']} ({meta['q1_unit']}, Δ={q1_step:g})",
        fontsize=11,
        fontweight="bold",
    )
    pct_safe = 100.0 * result.safe_poses / max(1, result.total_poses)
    pct_col = 100.0 * result.colliding_poses / max(1, result.total_poses)
    ax.set_title(
        f"2-DOF Collision Map ({meta['topology']})  |  Safe: {pct_safe:.1f}%  •  Colliding: {pct_col:.1f}%  ({len(xs)}×{len(thetas)} grid)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.4, color="#1f2937")
    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper right", framealpha=0.92, fontsize=9)

    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Interference Checker — Configuration Space &amp; 3D Viewer</title>
<link rel="icon" type="image/svg+xml" href="__LOGO_DATA_URI__" />
<style>
  :root {
    --os-page: #eef0f3;
    --os-bg: #ffffff;
    --os-surface: #f7f8fa;
    --os-hover: #f0f2f5;
    --os-border: #d9dee3;
    --os-border-strong: #c4cbd2;
    --os-divider: #e6e9ed;
    --os-text: #1f2328;
    --os-text-secondary: #57606a;
    --os-text-muted: #6e7781;
    --os-blue: #1659b5;
    --os-blue-hover: #114894;
    --os-blue-tint: #ebf3fc;
    --os-ok: #1a7f37;
    --os-ok-bg: #edf7f0;
    --os-warn: #9a6700;
    --os-warn-bg: #fdf6e3;
    --os-danger: #c62828;
    --os-danger-bg: #fdf2f2;
    --os-danger-border: #f1c4c4;
    --radius: 3px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 12px;
    line-height: 1.45;
    background: var(--os-page);
    color: var(--os-text);
    -webkit-font-smoothing: antialiased;
  }
  header {
    padding: 0 20px;
    min-height: 44px;
    background: var(--os-bg);
    border-bottom: 1px solid var(--os-border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .hdr-title {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 0;
    font-size: 14px;
    font-weight: 600;
    color: var(--os-text);
    letter-spacing: -0.01em;
  }
  .hdr-title svg { color: var(--os-blue); flex-shrink: 0; }
  .stats {
    display: flex;
    gap: 16px;
    font-size: 12px;
    color: var(--os-text-secondary);
    font-variant-numeric: tabular-nums;
    flex-wrap: wrap;
  }
  .stats strong { color: var(--os-text); font-weight: 600; }
  .main-grid {
    display: grid;
    grid-template-columns: minmax(460px, 1.15fr) minmax(380px, 0.85fr);
    gap: 12px;
    padding: 12px 16px;
    max-width: 1760px;
    margin: 0 auto;
  }
  .bottom-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    padding: 0 16px 16px;
    max-width: 1760px;
    margin: 0 auto;
  }
  @media (max-width: 1100px) {
    .main-grid { grid-template-columns: 1fr; }
    .bottom-grid { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--os-bg);
    border: 1px solid var(--os-border);
    border-radius: var(--radius);
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
  }
  .canvas-wrap {
    position: relative;
    width: 100%;
    overflow: hidden;
  }
  #mapCanvas {
    width: 100%;
    height: 480px;
    display: block;
    border: 1px solid var(--os-border);
    border-radius: var(--radius);
    cursor: crosshair;
    background: #ffffff;
    image-rendering: pixelated;
  }
  #glCanvas {
    width: 100%;
    height: 410px;
    display: block;
    border: 1px solid var(--os-border);
    border-radius: var(--radius);
    background: linear-gradient(180deg, #f3f5f8 0%, #e4e8ee 100%);
    cursor: grab;
  }
  #glCanvas:active { cursor: grabbing; }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    margin-bottom: 10px;
    font-size: 12px;
  }
  .controls label {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: var(--os-text-secondary);
    font-variant-numeric: tabular-nums;
  }
  .controls input[type="range"] {
    accent-color: var(--os-blue);
  }
  button {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    height: 27px;
    padding: 0 10px;
    background: var(--os-bg);
    color: var(--os-text);
    border: 1px solid var(--os-border-strong);
    border-radius: var(--radius);
    font-family: inherit;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: background-color 0.1s, border-color 0.1s;
  }
  button:hover:not(:disabled) { background: var(--os-hover); border-color: #aeb7c2; }
  button.active {
    background: var(--os-blue-tint);
    border-color: var(--os-blue);
    color: var(--os-blue);
  }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  h2 {
    margin: 0 0 10px;
    font-size: 11px;
    font-weight: 600;
    color: var(--os-text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .badge {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 2px;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.02em;
  }
  .badge.safe { background: var(--os-ok-bg); color: var(--os-ok); border: 1px solid #b7dfc2; }
  .badge.margin { background: var(--os-warn-bg); color: var(--os-warn); border: 1px solid #ead18d; }
  .badge.col { background: var(--os-danger-bg); color: var(--os-danger); border: 1px solid var(--os-danger-border); }
  .kv {
    display: grid;
    grid-template-columns: 125px 1fr;
    row-gap: 4px;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    margin-bottom: 8px;
  }
  .kv .k { color: var(--os-text-secondary); }
  .pair-list, .wp-list {
    max-height: 220px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 4px;
    margin-top: 6px;
  }
  .pair-item, .wp-item {
    font-size: 11.5px;
    font-variant-numeric: tabular-nums;
    padding: 5px 8px;
    border-radius: var(--radius);
    background: var(--os-surface);
    border: 1px solid var(--os-divider);
    display: flex;
    justify-content: space-between;
    gap: 8px;
  }
  .pair-item, .wp-item { cursor: pointer; }
  .pair-item:hover, .wp-item:hover { border-color: var(--os-blue); background: var(--os-blue-tint); }
  .pair-item.selected { border-color: var(--os-danger); background: var(--os-danger-bg); color: var(--os-danger); }
  .hint { font-size: 11.5px; color: var(--os-text-muted); line-height: 1.45; }
  .legend {
    display: flex;
    gap: 14px;
    font-size: 11.5px;
    color: var(--os-text-secondary);
    margin-top: 8px;
    flex-wrap: wrap;
  }
  .swatch {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    vertical-align: -1px;
    margin-right: 5px;
  }
  .sliders {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-top: 10px;
    font-size: 12px;
  }
  .slider-box {
    background: var(--os-surface);
    border: 1px solid var(--os-divider);
    border-radius: var(--radius);
    padding: 7px 10px;
  }
  .slider-box input[type=range] {
    width: 100%;
    margin-top: 5px;
    accent-color: var(--os-blue);
  }
  .slider-hdr {
    display: flex;
    justify-content: space-between;
    color: var(--os-text-secondary);
    font-variant-numeric: tabular-nums;
  }
  .slider-hdr strong { color: var(--os-text); font-weight: 600; }
  details.fmt-details {
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid var(--os-divider);
  }
  details.fmt-details summary {
    cursor: pointer;
    font-size: 11.5px;
    font-weight: 500;
    color: var(--os-text-secondary);
    user-select: none;
  }
  .format-info {
    margin-top: 6px;
    padding: 8px 10px;
    background: var(--os-surface);
    border: 1px solid var(--os-divider);
    border-radius: var(--radius);
    font-size: 11.5px;
    color: var(--os-text-secondary);
    line-height: 1.45;
  }
  .format-info dl { margin: 0; display: grid; grid-template-columns: 115px 1fr; gap: 4px 10px; }
  .format-info dt { font-weight: 600; color: var(--os-text); }
  .format-info dd { margin: 0; }
  .format-info code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    background: var(--os-bg);
    border: 1px solid var(--os-divider);
    border-radius: 2px;
    padding: 0 3px;
  }
</style>
</head>
<body>
<header>
  <h1 class="hdr-title">
    <img src="__LOGO_DATA_URI__" alt="" width="22" height="22" style="display:block;flex-shrink:0;" />
    <span>Interference Checker — Configuration Space &amp; 3D Viewer</span>
  </h1>
  <div class="stats" id="headerStats"></div>
</header>

<div class="main-grid">
  <div class="card">
    <h2>
      <span>2D Configuration Space</span>
      <span id="pathBadge"></span>
    </h2>
    <div class="controls">
      <label id="marginControl">
        Clearance offset (<span id="clrUnitLabel"></span>):
        <input type="range" id="marginSlider" min="0" max="1" step="0.01" value="0" />
        <strong id="marginValue">0</strong>
      </label>
      <button id="pathModeBtn">Path planner: Off</button>
      <button id="playPathBtn" disabled>Play path</button>
      <button id="clearPathBtn">Clear path</button>
      <button id="clearFilterBtn" style="display:none">Show all pairs</button>
      <span style="margin-left:auto;display:inline-flex;gap:4px;align-items:center;flex-wrap:wrap;">
        <span class="hint" style="margin-right:2px;">Export:</span>
        <button id="dlPngBtn">PNG</button>
        <button id="dlCsvBtn">CSV</button>
        <button id="dlJsonBtn">JSON</button>
        <button id="dlJavaBtn">Java</button>
        <button id="dlCppBtn">C++</button>
        <button id="dlPyBtn">Python</button>
      </span>
    </div>
    <div class="canvas-wrap">
      <canvas id="mapCanvas" width="960" height="580"></canvas>
    </div>
    <div class="legend">
      <span><i class="swatch" style="background:#cf222e"></i>Collision</span>
      <span><i class="swatch" style="background:#d4a72c"></i>Within margin</span>
      <span><i class="swatch" style="background:#2da44e"></i>Safe</span>
      <span><i class="swatch" style="background:#1659b5"></i>Minimal straight-line path</span>
    </div>
    <details class="fmt-details">
      <summary>Download format info</summary>
      <div class="format-info">
        <dl>
          <dt>PNG</dt>
          <dd>High-res pixel-sharp 2D map with axis intervals (<code>Δ</code>), legend, stats, and any active path.</dd>
          <dt>CSV</dt>
          <dd>One row per pose: <code>q1, q2, colliding (0/1), margin_violation (0/1), clearance, colliding_pairs</code>.</dd>
          <dt>JSON</dt>
          <dd>Full payload with <code>axes</code> (units, step <code>Δ</code>, wraparound, excluded ranges), 2D grids, and <code>safe_theta_intervals_by_x</code>.</dd>
          <dt>Java / C++ / Python</dt>
          <dd>Drop-in file (<code>InterferenceMap.java</code>, <code>interference_map.hpp</code>, <code>interference_map.py</code>) with axis bounds, step size, wrap flags, and 2D boolean array <code>[q1_idx][q2_idx]</code> where <code>true</code> = collision <strong>or</strong> within clearance margin.</dd>
        </dl>
      </div>
    </details>
  </div>

  <div class="card" id="vizCard">
    <h2>
      <span>3D Assembly Preview</span>
      <span id="vizPoseBadge"></span>
    </h2>
    <div class="controls">
      <button data-view="iso">Iso</button>
      <button data-view="side">Side</button>
      <button data-view="front">Front</button>
      <button data-view="top">Top</button>
      <span class="hint" style="margin-left:auto;">Drag: orbit · Right/Shift-drag: pan · Scroll: zoom</span>
    </div>
    <canvas id="glCanvas"></canvas>
    <div class="sliders">
      <div class="slider-box">
        <div class="slider-hdr"><span id="q1SliderLabel">Joint 1</span><strong id="xSliderVal">—</strong></div>
        <input type="range" id="xSlider" min="0" max="1" step="1" value="0" />
      </div>
      <div class="slider-box">
        <div class="slider-hdr"><span id="q2SliderLabel">Joint 2</span><strong id="thSliderVal">—</strong></div>
        <input type="range" id="thSlider" min="0" max="1" step="1" value="0" />
      </div>
    </div>
    <div class="legend" style="margin-top:8px;">
      <span><i class="swatch" style="background:#8e99a8"></i>Base / Static</span>
      <span><i class="swatch" style="background:#1e6bd6"></i>Link 1</span>
      <span><i class="swatch" style="background:#1f9d55"></i>Link 2</span>
      <span><i class="swatch" style="background:#d92d20"></i>Colliding part</span>
    </div>
  </div>
</div>

<div class="bottom-grid">
  <div class="card">
    <h2>Inspected Pose</h2>
    <div id="poseInfo" class="hint">Hover or click any cell on the map (or drag the 3D sliders) to inspect coordinates, clearance, and colliding parts.</div>
  </div>

  <div class="card">
    <h2>
      <span>Minimal Straight-Line Path</span>
      <button id="copyWpBtn" style="display:none;text-transform:none;letter-spacing:0;">Copy JSON</button>
    </h2>
    <div id="pathInfo" class="hint">Enable <strong>Path planner</strong> and click a Start and Goal pose on the map to compute a collision-free trajectory with the fewest straight-line segments.</div>
    <div class="wp-list" id="wpList"></div>
  </div>

  <div class="card">
    <h2>Top Colliding Part Pairs</h2>
    <div class="hint">Click a pair to isolate poses where that specific pair collides.</div>
    <div class="pair-list" id="pairList"></div>
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;
const VIZ = __VIZ_JSON__;

const xs = DATA.x_values;
const thetas = DATA.theta_values;
const nx = xs.length;
const nt = thetas.length;
const hasClearance = DATA.clearance_grid !== null;
const hasMarginGrid = DATA.margin_violation_grid && DATA.summary && DATA.summary.margin_violating_poses > 0;
const AX = DATA.axes || {
  q1_label: "Elevator Height x",
  q2_label: "Arm Angle θ",
  q1_unit: DATA.units.x,
  q2_unit: DATA.units.theta,
  topology: "serial",
};
document.getElementById("q1SliderLabel").textContent = AX.q1_label;
document.getElementById("q2SliderLabel").textContent = AX.q2_label;

const canvas = document.getElementById("mapCanvas");
const ctx = canvas.getContext("2d");

const PAD = { left: 66, right: 20, top: 16, bottom: 44 };
let mapCssW = 760, mapCssH = 480, mapDpr = 1;
let plotW = mapCssW - PAD.left - PAD.right;
let plotH = mapCssH - PAD.top - PAD.bottom;

function syncMapCanvasResolution() {
  const cw = Math.max(320, Math.round(canvas.clientWidth || 760));
  const ch = Math.max(260, Math.round(canvas.clientHeight || 480));
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const bw = Math.round(cw * dpr);
  const bh = Math.round(ch * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  mapCssW = cw;
  mapCssH = ch;
  mapDpr = dpr;
  plotW = Math.max(10, mapCssW - PAD.left - PAD.right);
  plotH = Math.max(10, mapCssH - PAD.top - PAD.bottom);
}

let liveMargin = DATA.summary.clearance_margin || 0;
let filterPairId = null;
let lockedCell = { ix: Math.floor(nx / 2), it: Math.floor(nt / 2) };
let hoverCell = null;
let pathMode = false;
let pathStart = null;
let pathGoal = null;
let minimalWaypoints = null; // Array of { ix, it } simplified to minimal straight-line segments
let rawGridPathLen = 0;
let animPlaying = false;
let animFrac = 0; // 0..1 along minimalWaypoints
let animPose = null; // { xVal, thVal, ix, it }
let animRaf = null;
let lastAnimTs = 0;

// Offscreen cached heatmap layer (1px-per-cell ImageData) so hover/margin slider/animation run at 60 FPS
let heatmapOffscreen = document.createElement("canvas");
heatmapOffscreen.width = Math.max(1, nt);
heatmapOffscreen.height = Math.max(1, nx);
const heatmapOctx = heatmapOffscreen.getContext("2d");
const heatmapImgData = heatmapOctx.createImageData(Math.max(1, nt), Math.max(1, nx));
const heatmapPixels = new Uint32Array(heatmapImgData.data.buffer);
const _isLE = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
function _packRGBA(r, g, b) {
  return _isLE
    ? ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0
    : ((r << 24) | (g << 16) | (b << 8) | 255) >>> 0;
}
const _COL_RGBA = _packRGBA(207, 34, 46);
const _MARG_RGBA = _packRGBA(212, 167, 44);
const _SAFE_RGBA = _packRGBA(45, 164, 78);
const _CLR_LUT = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  const t = i / 255;
  _CLR_LUT[i] = _packRGBA(
    Math.round(35 + t * 88),
    Math.round(132 + t * 82),
    Math.round(92 + t * 50)
  );
}
let heatmapDirty = true;

let maxClearance = 1e-3;
if (hasClearance) {
  const vals = [];
  for (let ix = 0; ix < nx; ix++) {
    for (let it = 0; it < nt; it++) {
      const v = DATA.clearance_grid[ix][it];
      if (v !== null && v > 0) vals.push(v);
    }
  }
  vals.sort((a, b) => a - b);
  if (vals.length > 0) {
    maxClearance = Math.max(vals[Math.floor(vals.length * 0.95)], 1e-3);
  }
}

const marginSlider = document.getElementById("marginSlider");
const marginValue = document.getElementById("marginValue");
document.getElementById("clrUnitLabel").textContent = DATA.units.clearance;
if (hasClearance) {
  const sliderMax = Math.max(maxClearance, liveMargin * 1.5, 0.5);
  marginSlider.max = sliderMax.toFixed(3);
  marginSlider.step = (sliderMax / 200).toFixed(4);
  marginSlider.value = liveMargin;
  marginValue.textContent = liveMargin.toFixed(3);
} else {
  document.getElementById("marginControl").style.display = "none";
}

const xSlider = document.getElementById("xSlider");
const thSlider = document.getElementById("thSlider");
xSlider.max = String(Math.max(0, nx - 1));
thSlider.max = String(Math.max(0, nt - 1));
xSlider.value = String(lockedCell.ix);
thSlider.value = String(lockedCell.it);

function isColliding(ix, it) {
  if (filterPairId !== null) {
    return DATA.colliding_pair_ids[ix][it].includes(filterPairId);
  }
  return DATA.collision_grid[ix][it] === 1;
}

function isMarginViolated(ix, it) {
  if (isColliding(ix, it)) return false;
  if (hasClearance) {
    const v = DATA.clearance_grid[ix][it];
    return v !== null && liveMargin > 0 && v < liveMargin;
  }
  return filterPairId === null && DATA.margin_violation_grid && DATA.margin_violation_grid[ix][it] === 1;
}

function isUnsafe(ix, it) {
  return isColliding(ix, it) || isMarginViolated(ix, it);
}

function rebuildHeatmapLayer() {
  let col = 0, marg = 0, safe = 0;
  const clrSpan = Math.max(maxClearance - liveMargin, 1e-6);
  const invSpan = 255.0 / clrSpan;
  for (let ix = 0; ix < nx; ix++) {
    const rowOff = (nx - 1 - ix) * nt;
    const cRow = DATA.collision_grid[ix];
    const mRow = DATA.margin_violation_grid ? DATA.margin_violation_grid[ix] : null;
    const pRow = DATA.colliding_pair_ids[ix];
    const clrRow = hasClearance ? DATA.clearance_grid[ix] : null;
    for (let it = 0; it < nt; it++) {
      const isCol = filterPairId !== null ? pRow[it].includes(filterPairId) : cRow[it] === 1;
      if (isCol) {
        heatmapPixels[rowOff + it] = _COL_RGBA;
        col++;
      } else if (clrRow !== null && clrRow[it] !== null) {
        const v = clrRow[it];
        if (liveMargin > 0 && v < liveMargin) {
          heatmapPixels[rowOff + it] = _MARG_RGBA;
          marg++;
        } else {
          const idx = Math.max(0, Math.min(255, Math.round((v - liveMargin) * invSpan)));
          heatmapPixels[rowOff + it] = _CLR_LUT[idx];
          safe++;
        }
      } else if (filterPairId === null && mRow !== null && mRow[it] === 1) {
        heatmapPixels[rowOff + it] = _MARG_RGBA;
        marg++;
      } else {
        heatmapPixels[rowOff + it] = _SAFE_RGBA;
        safe++;
      }
    }
  }
  heatmapOctx.putImageData(heatmapImgData, 0, 0);
  heatmapDirty = false;
  const tot = nx * nt;
  const showMarginStat = hasClearance || hasMarginGrid || marg > 0;
  document.getElementById("headerStats").innerHTML =
    `<span>Grid: <strong>${nx}×${nt}</strong></span>` +
    `<span>Safe: <strong style="color:#1a7f37">${(100*safe/tot).toFixed(1)}%</strong></span>` +
    (showMarginStat ? `<span>Margin: <strong style="color:#9a6700">${(100*marg/tot).toFixed(1)}%</strong></span>` : "") +
    `<span>Colliding: <strong style="color:#c62828">${(100*col/tot).toFixed(1)}%</strong></span>`;
}

function cellToCanvasCenter(ix, it) {
  const cw = plotW / nt;
  const ch = plotH / nx;
  return {
    cx: PAD.left + (it + 0.5) * cw,
    cy: PAD.top + (nx - 1 - ix + 0.5) * ch,
  };
}

const wrapX = Boolean(AX.q1_wrap);
const wrapT = Boolean(AX.q2_wrap);
const q1StepVal = nx > 1 ? Math.abs(xs[1] - xs[0]) : 0;
const q2StepVal = nt > 1 ? Math.abs(thetas[1] - thetas[0]) : 0;
function fmtStep(val) {
  if (!Number.isFinite(val) || val <= 0) return "0";
  return String(Number(val.toFixed(4)));
}
function wrappedDelta(a, b, n, wrap) {
  let d = b - a;
  if (wrap && n > 1) {
    if (d > n / 2) d -= n;
    else if (d < -n / 2) d += n;
  }
  return d;
}
function wrapIdx(v, n) {
  return ((v % n) + n) % n;
}
function traceWrappedPolyline(g, wps, ptFn) {
  g.beginPath();
  for (let i = 0; i < wps.length - 1; i++) {
    const a = wps[i], b = wps[i + 1];
    const dx = wrappedDelta(a.ix, b.ix, nx, wrapX);
    const dt = wrappedDelta(a.it, b.it, nt, wrapT);
    const wraps = (dx !== b.ix - a.ix) || (dt !== b.it - a.it);
    if (!wraps) {
      const p0 = ptFn(a.ix, a.it), p1 = ptFn(b.ix, b.it);
      g.moveTo(p0.cx, p0.cy);
      g.lineTo(p1.cx, p1.cy);
    } else {
      const steps = Math.max(4, Math.ceil(Math.hypot(dx, dt) * 2));
      let pFx = a.ix, pFt = a.it;
      const p0 = ptFn(pFx, pFt);
      g.moveTo(p0.cx, p0.cy);
      for (let s = 1; s <= steps; s++) {
        const f = s / steps;
        let fx = a.ix + f * dx, ft = a.it + f * dt;
        if (wrapX) fx = ((fx % nx) + nx) % nx;
        if (wrapT) ft = ((ft % nt) + nt) % nt;
        const pt = ptFn(fx, ft);
        if (Math.abs(fx - pFx) > nx * 0.5 || Math.abs(ft - pFt) > nt * 0.5) {
          g.moveTo(pt.cx, pt.cy);
        } else {
          g.lineTo(pt.cx, pt.cy);
        }
        pFx = fx; pFt = ft;
      }
    }
  }
}

// Conservative continuous line-of-sight check between two grid cells (never clips corners, wraparound-aware)
function lineOfSight(ix0, it0, ix1, it1) {
  const dx = wrappedDelta(ix0, ix1, nx, wrapX);
  const dt = wrappedDelta(it0, it1, nt, wrapT);
  const steps = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dt)) * 1.5));
  let prevIx = ix0, prevIt = it0;
  for (let s = 0; s <= steps; s++) {
    const f = s / steps;
    let rix = Math.round(ix0 + f * dx);
    let rit = Math.round(it0 + f * dt);
    if (wrapX) rix = wrapIdx(rix, nx);
    if (wrapT) rit = wrapIdx(rit, nt);
    if (rix < 0 || rix >= nx || rit < 0 || rit >= nt || isUnsafe(rix, rit)) return false;
    // Guard diagonal cell transitions so segments never sneak through touching obstacle corners
    if (rix !== prevIx && rit !== prevIt) {
      if (isUnsafe(prevIx, rit) || isUnsafe(rix, prevIt)) return false;
    }
    prevIx = rix;
    prevIt = rit;
  }
  return true;
}

// Fast binary min-heap for Lazy Theta* / A*
class MinHeap {
  constructor() { this.a = []; }
  get size() { return this.a.length; }
  push(k, p) {
    const a = this.a;
    a.push([p, k]);
    let i = a.length - 1;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (a[parent][0] <= a[i][0]) break;
      const tmp = a[parent]; a[parent] = a[i]; a[i] = tmp;
      i = parent;
    }
  }
  pop() {
    const a = this.a;
    const top = a[0];
    const last = a.pop();
    if (a.length > 0) {
      a[0] = last;
      let i = 0;
      const n = a.length;
      while (true) {
        let l = (i << 1) + 1, r = l + 1, sm = i;
        if (l < n && a[l][0] < a[sm][0]) sm = l;
        if (r < n && a[r][0] < a[sm][0]) sm = r;
        if (sm === i) break;
        const tmp = a[i]; a[i] = a[sm]; a[sm] = tmp;
        i = sm;
      }
    }
    return top;
  }
}

// Exact DP minimization of straight-line segment count (tie-broken by shortest Euclidean length)
function minimizeStraightSegments(rawPts) {
  if (!rawPts || rawPts.length <= 2) return rawPts;

  // Subsample densely (capped at ~260 candidate nodes) so DP runs in < 5ms even on 151x361 grids
  const maxNodes = 260;
  let pts = rawPts;
  if (rawPts.length > maxNodes) {
    pts = [rawPts[0]];
    const stride = (rawPts.length - 1) / (maxNodes - 1);
    for (let k = 1; k < maxNodes - 1; k++) {
      const p = rawPts[Math.round(k * stride)];
      const prev = pts[pts.length - 1];
      if (p.ix !== prev.ix || p.it !== prev.it) pts.push(p);
    }
    pts.push(rawPts[rawPts.length - 1]);
  }

  const m = pts.length;
  const dpSeg = new Int32Array(m).fill(1e9);
  const dpLen = new Float64Array(m).fill(Infinity);
  const prevIdx = new Int32Array(m).fill(-1);
  dpSeg[0] = 0;
  dpLen[0] = 0;

  for (let i = 0; i < m - 1; i++) {
    if (dpSeg[i] >= 1e9) continue;
    const pi = pts[i];
    for (let j = m - 1; j > i; j--) {
      // Prune if even 1 extra segment cannot beat current best segment count at j
      if (dpSeg[i] + 1 > dpSeg[j]) continue;
      const pj = pts[j];
      const segLen = Math.hypot(
        wrappedDelta(pi.ix, pj.ix, nx, wrapX),
        wrappedDelta(pi.it, pj.it, nt, wrapT)
      );
      if (dpSeg[i] + 1 === dpSeg[j] && dpLen[i] + segLen >= dpLen[j] - 1e-6) continue;
      if (lineOfSight(pi.ix, pi.it, pj.ix, pj.it)) {
        dpSeg[j] = dpSeg[i] + 1;
        dpLen[j] = dpLen[i] + segLen;
        prevIdx[j] = i;
      }
    }
  }

  if (prevIdx[m - 1] === -1) return rawPts;
  const out = [];
  let cur = m - 1;
  while (cur !== -1) {
    out.push(pts[cur]);
    cur = prevIdx[cur];
  }
  return out.reverse();
}

// Eliminate redundant turns & tiny bevel stubs (e.g. rounded obstacle peaks) by collapsing A-B-C-D -> A-M-D
function tryCollapseThreeToTwo(wps) {
  if (!wps || wps.length <= 2) return wps;
  let cur = wps.slice();
  let improved = true;
  while (improved && cur.length >= 3) {
    improved = false;
    // 1) Try direct 2->1 skip first
    for (let i = 0; i + 2 < cur.length; i++) {
      if (lineOfSight(cur[i].ix, cur[i].it, cur[i + 2].ix, cur[i + 2].it)) {
        cur.splice(i + 1, 1);
        improved = true;
        break;
      }
    }
    if (improved) continue;

    // 2) For every 4 consecutive waypoints A-B-C-D (shortest middle segment B-C first!),
    //    search for a single free-space corner M replacing B & C (3 -> 2 segments).
    const idxs = [];
    for (let i = 0; i + 3 < cur.length; i++) {
      const b = cur[i + 1], c = cur[i + 2];
      const lenBC = Math.hypot(
        wrappedDelta(b.ix, c.ix, nx, wrapX),
        wrappedDelta(b.it, c.it, nt, wrapT)
      );
      idxs.push([lenBC, i]);
    }
    idxs.sort((u, v) => u[0] - v[0]);

    for (const [, i] of idxs) {
      const A = cur[i], B = cur[i + 1], C = cur[i + 2], D = cur[i + 3];
      let bestM = null, bestLen = Infinity;

      const tryM = (ixRaw, itRaw) => {
        const ix = wrapX ? wrapIdx(Math.round(ixRaw), nx) : Math.round(ixRaw);
        const it = wrapT ? wrapIdx(Math.round(itRaw), nt) : Math.round(itRaw);
        if (ix < 0 || ix >= nx || it < 0 || it >= nt || isUnsafe(ix, it)) return;
        const len =
          Math.hypot(wrappedDelta(A.ix, ix, nx, wrapX), wrappedDelta(A.it, it, nt, wrapT)) +
          Math.hypot(wrappedDelta(ix, D.ix, nx, wrapX), wrappedDelta(it, D.it, nt, wrapT));
        if (len >= bestLen - 1e-6) return;
        if (lineOfSight(A.ix, A.it, ix, it) && lineOfSight(ix, it, D.ix, D.it)) {
          bestLen = len;
          bestM = { ix, it };
        }
      };

      const dBCx = wrappedDelta(B.ix, C.ix, nx, wrapX);
      const dBCt = wrappedDelta(B.it, C.it, nt, wrapT);
      const midX = B.ix + 0.5 * dBCx;
      const midT = B.it + 0.5 * dBCt;

      // Exact L-corners and midpoint
      tryM(midX, midT);
      tryM(B.ix, C.it);
      tryM(C.ix, B.it);
      tryM(A.ix, D.it);
      tryM(D.ix, A.it);

      // Ray intersection of AB and CD (in wrapped coordinates anchored at A)
      const a1 = wrappedDelta(A.ix, B.ix, nx, wrapX), b1 = wrappedDelta(A.it, B.it, nt, wrapT);
      const cRelX = a1 + dBCx, cRelT = b1 + dBCt;
      const a2 = wrappedDelta(C.ix, D.ix, nx, wrapX), b2 = wrappedDelta(C.it, D.it, nt, wrapT);
      const det = a1 * b2 - b1 * a2;
      const anchors = [[midX, midT]];
      if (Math.abs(det) > 1e-6) {
        const t = (cRelX * b2 - cRelT * a2) / det;
        if (Math.abs(t) < 20) {
          const intX = A.ix + t * a1, intT = A.it + t * b1;
          tryM(intX, intT);
          anchors.push([intX, intT]);
        }
      }

      // Outward normal rays from midpoint of B-C (lifts apex cleanly off rounded obstacle tips)
      const bcLen = Math.hypot(dBCx, dBCt);
      if (bcLen > 1e-6) {
        const nx_ = -dBCt / bcLen, nt_ = dBCx / bcLen;
        for (const r of [1, 2, 3, 4, 6, 8, 12, 16, 22]) {
          tryM(midX + r * nx_, midT + r * nt_);
          tryM(midX - r * nx_, midT - r * nt_);
        }
      }

      // Local ring & neighborhood search around both apex intersection and B-C midpoint
      for (const [ax0, at0] of anchors) {
        for (const r of [1, 2, 3, 5, 8, 12, 18]) {
          for (const [dx, dt] of [[-r,0],[r,0],[0,-r],[0,r],[-r,-r],[-r,r],[r,-r],[r,r]]) {
            tryM(ax0 + dx, at0 + dt);
          }
        }
      }

      // Coarse padded sweep around A-B-C-D if still uncollapsed
      if (!bestM) {
        const ptsX = [A.ix, B.ix, C.ix, D.ix], ptsT = [A.it, B.it, C.it, D.it];
        const xLo = Math.max(0, Math.min(...ptsX) - 14), xHi = Math.min(nx - 1, Math.max(...ptsX) + 14);
        const tLo = Math.max(0, Math.min(...ptsT) - 14), tHi = Math.min(nt - 1, Math.max(...ptsT) + 14);
        const gs = 10;
        for (let a = 0; a < gs; a++) {
          const ix = xLo + (a / (gs - 1)) * (xHi - xLo);
          for (let b = 0; b < gs; b++) {
            tryM(ix, tLo + (b / (gs - 1)) * (tHi - tLo));
          }
        }
      }

      if (bestM) {
        // Tighten M back toward the obstacle boundary for shortest clean path
        for (const step of [4, 2, 1]) {
          let moved = true;
          while (moved) {
            moved = false;
            const c = bestM;
            for (const [dx, dt] of [[-step,0],[step,0],[0,-step],[0,step],[-step,-step],[-step,step],[step,-step],[step,step]]) {
              const prev = bestLen;
              tryM(c.ix + dx, c.it + dt);
              if (bestLen < prev - 1e-6) moved = true;
            }
          }
        }
        cur.splice(i + 1, 2, bestM);
        improved = true;
        break;
      }
    }
  }
  return cur;
}

// Search globally for the shortest collision-free 2-segment path Start -> M -> Goal (wraparound-aware)
function findBestTwoSegmentPath(start, goal) {
  let bestM = null;
  let bestLen = Infinity;

  const tryM = (ixRaw, itRaw) => {
    const ix = wrapX ? wrapIdx(ixRaw, nx) : ixRaw;
    const it = wrapT ? wrapIdx(itRaw, nt) : itRaw;
    if (ix < 0 || ix >= nx || it < 0 || it >= nt || isUnsafe(ix, it)) return;
    const len =
      Math.hypot(wrappedDelta(start.ix, ix, nx, wrapX), wrappedDelta(start.it, it, nt, wrapT)) +
      Math.hypot(wrappedDelta(ix, goal.ix, nx, wrapX), wrappedDelta(it, goal.it, nt, wrapT));
    if (len >= bestLen - 1e-6) return;
    if (lineOfSight(start.ix, start.it, ix, it) && lineOfSight(ix, it, goal.ix, goal.it)) {
      bestLen = len;
      bestM = { ix, it };
    }
  };

  // Axis-aligned L-corners first
  tryM(start.ix, goal.it);
  tryM(goal.ix, start.it);

  // Coarse global sweep across free space (e.g. 24x24 grid)
  const gx = Math.min(24, nx);
  const gt = Math.min(24, nt);
  for (let a = 0; a < gx; a++) {
    const ix = Math.round(a * (nx - 1) / Math.max(1, gx - 1));
    for (let b = 0; b < gt; b++) {
      const it = Math.round(b * (nt - 1) / Math.max(1, gt - 1));
      tryM(ix, it);
    }
  }
  if (!bestM) return null;

  // Local coordinate refinement to tighten the corner right onto the obstacle boundary
  for (let step of [8, 4, 2, 1]) {
    let moved = true;
    while (moved) {
      moved = false;
      const cur = bestM;
      for (const [dx, dt] of [[-step,0],[step,0],[0,-step],[0,step],[-step,-step],[-step,step],[step,-step],[step,step]]) {
        const before = bestLen;
        tryM(cur.ix + dx, cur.it + dt);
        if (bestLen < before - 1e-6) moved = true;
      }
    }
  }
  return [start, bestM, goal];
}

// Compute minimal straight-line path: 1-segment LOS -> global 2-segment search -> A* + exact DP minimization
function findMinimalStraightPath(start, goal) {
  if (isUnsafe(start.ix, start.it) || isUnsafe(goal.ix, goal.it)) return null;
  if (start.ix === goal.ix && start.it === goal.it) {
    rawGridPathLen = 1;
    return [start];
  }

  // 1) 1-segment straight line
  if (lineOfSight(start.ix, start.it, goal.ix, goal.it)) {
    rawGridPathLen = 2;
    return [start, goal];
  }

  // 2) Global optimal 2-segment path (guarantees minimal 2 segments whenever any single-turn path exists!)
  const twoSeg = findBestTwoSegmentPath(start, goal);
  if (twoSeg) {
    rawGridPathLen = Math.round(
      Math.hypot(twoSeg[1].ix - start.ix, twoSeg[1].it - start.it) +
      Math.hypot(goal.ix - twoSeg[1].ix, goal.it - twoSeg[1].it)
    );
    return twoSeg;
  }

  // 3) Run fast binary-heap A* to get a globally valid collision-free path for >=3 segment mazes
  const key = (ix, it) => ix * nt + it;
  const N = nx * nt;
  const gScore = new Float64Array(N).fill(Infinity);
  const cameFrom = new Int32Array(N).fill(-1);
  const closed = new Uint8Array(N);
  const heap = new MinHeap();

  const sKey = key(start.ix, start.it);
  const gKey = key(goal.ix, goal.it);
  gScore[sKey] = 0;
  heap.push(sKey, Math.hypot(wrappedDelta(start.ix, goal.ix, nx, wrapX), wrappedDelta(start.it, goal.it, nt, wrapT)));

  const dirs = [
    [-1, 0, 1], [1, 0, 1], [0, -1, 1], [0, 1, 1],
    [-1, -1, 1.41421356], [-1, 1, 1.41421356], [1, -1, 1.41421356], [1, 1, 1.41421356],
  ];

  let found = false;
  while (heap.size > 0) {
    const [, cur] = heap.pop();
    if (closed[cur]) continue;
    if (cur === gKey) { found = true; break; }
    closed[cur] = 1;
    const cix = Math.floor(cur / nt), cit = cur % nt;
    const curG = gScore[cur];

    for (let d = 0; d < 8; d++) {
      let nix = cix + dirs[d][0], nit = cit + dirs[d][1];
      if (wrapX) nix = wrapIdx(nix, nx);
      if (wrapT) nit = wrapIdx(nit, nt);
      if (nix < 0 || nix >= nx || nit < 0 || nit >= nt) continue;
      if (isUnsafe(nix, nit)) continue;
      if (d >= 4 && (isUnsafe(cix, nit) || isUnsafe(nix, cit))) continue;
      const nk = nix * nt + nit;
      if (closed[nk]) continue;
      const ng = curG + dirs[d][2];
      if (ng < gScore[nk]) {
        gScore[nk] = ng;
        cameFrom[nk] = cur;
        heap.push(nk, ng + Math.hypot(wrappedDelta(nix, goal.ix, nx, wrapX), wrappedDelta(nit, goal.it, nt, wrapT)));
      }
    }
  }
  if (!found) return null;

  const rawPath = [];
  let p = gKey;
  while (p !== -1) {
    rawPath.push({ ix: Math.floor(p / nt), it: p % nt });
    p = cameFrom[p];
  }
  rawPath.reverse();
  rawGridPathLen = rawPath.length;

  // 4) Exact DP minimum-segment simplification + 3->2 corner collapse
  return tryCollapseThreeToTwo(minimizeStraightSegments(rawPath));
}

function render2D() {
  syncMapCanvasResolution();
  if (heatmapDirty) rebuildHeatmapLayer();

  // Draw crisp pixel-exact heatmap in device pixels (zero bilinear blur!)
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(
    heatmapOffscreen,
    Math.round(PAD.left * mapDpr),
    Math.round(PAD.top * mapDpr),
    Math.round(plotW * mapDpr),
    Math.round(plotH * mapDpr)
  );

  // Switch to logical CSS coordinates scaled by DPR for crisp text & hairlines
  ctx.setTransform(mapDpr, 0, 0, mapDpr, 0, 0);

  const cw = plotW / nt;
  const ch = plotH / nx;

  // Border & ticks
  ctx.strokeStyle = "#c4cbd2";
  ctx.lineWidth = 1;
  ctx.strokeRect(PAD.left + 0.5, PAD.top + 0.5, plotW - 1, plotH - 1);

  ctx.fillStyle = "#57606a";
  ctx.font = "11px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  ctx.textAlign = "center";
  const xTickCount = Math.min(9, nt);
  for (let i = 0; i < xTickCount; i++) {
    const it = Math.round(i * (nt - 1) / Math.max(1, xTickCount - 1));
    const px = PAD.left + (it + 0.5) * cw;
    ctx.beginPath();
    ctx.moveTo(px, PAD.top + plotH);
    ctx.lineTo(px, PAD.top + plotH + 4);
    ctx.stroke();
    ctx.fillText(thetas[it].toFixed(0), px, PAD.top + plotH + 17);
  }
  ctx.fillText(`${AX.q2_label} (${AX.q2_unit}, Δ=${fmtStep(q2StepVal)}${wrapT ? ", wrap" : ""})`, PAD.left + plotW / 2, mapCssH - 8);

  ctx.textAlign = "right";
  const yTickCount = Math.min(7, nx);
  for (let i = 0; i < yTickCount; i++) {
    const ix = Math.round(i * (nx - 1) / Math.max(1, yTickCount - 1));
    const py = PAD.top + (nx - 1 - ix + 0.5) * ch;
    ctx.beginPath();
    ctx.moveTo(PAD.left - 4, py);
    ctx.lineTo(PAD.left, py);
    ctx.stroke();
    ctx.fillText(xs[ix].toFixed(1), PAD.left - 8, py + 4);
  }

  ctx.save();
  ctx.translate(15, PAD.top + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillText(`${AX.q1_label} (${AX.q1_unit}, Δ=${fmtStep(q1StepVal)}${wrapX ? ", wrap" : ""})`, 0, 0);
  ctx.restore();

  // Direct dashed reference line when path has >1 segment
  if (pathStart && pathGoal && minimalWaypoints && minimalWaypoints.length > 2) {
    ctx.strokeStyle = "rgba(31,35,40,0.45)";
    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1.5;
    traceWrappedPolyline(ctx, [pathStart, pathGoal], cellToCanvasCenter);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Minimal straight-line segments + numbered waypoints (wraparound-aware)
  if (minimalWaypoints && minimalWaypoints.length > 1) {
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 5;
    ctx.lineJoin = "round";
    traceWrappedPolyline(ctx, minimalWaypoints, cellToCanvasCenter);
    ctx.stroke();

    ctx.strokeStyle = "#1659b5";
    ctx.lineWidth = 2.5;
    ctx.stroke();

    minimalWaypoints.forEach((pt, idx) => {
      const c = cellToCanvasCenter(pt.ix, pt.it);
      const isEnd = idx === 0 || idx === minimalWaypoints.length - 1;
      ctx.fillStyle = idx === 0 ? "#1659b5" : (idx === minimalWaypoints.length - 1 ? "#1f2328" : "#ffffff");
      ctx.strokeStyle = "#1659b5";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(c.cx, c.cy, isEnd ? 8 : 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isEnd ? "#ffffff" : "#1f2328";
      ctx.font = "600 10px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(String(idx), c.cx, c.cy + 3.5);
    });
  } else if (pathStart) {
    const c = cellToCanvasCenter(pathStart.ix, pathStart.it);
    ctx.fillStyle = "#1659b5";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(c.cx, c.cy, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Animated playhead marker
  if (animPose) {
    const c = cellToCanvasCenter(animPose.ix, animPose.it);
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#1659b5";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(c.cx, c.cy, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Crosshair for hovered / locked cell
  const active = animPose ? { ix: Math.round(animPose.ix), it: Math.round(animPose.it) } : (hoverCell || lockedCell);
  if (active) {
    const c = cellToCanvasCenter(active.ix, active.it);
    ctx.strokeStyle = "rgba(31,35,40,0.35)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PAD.left, c.cy);
    ctx.lineTo(PAD.left + plotW, c.cy);
    ctx.moveTo(c.cx, PAD.top);
    ctx.lineTo(c.cx, PAD.top + plotH);
    ctx.stroke();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(c.cx - Math.max(cw/2, 3.5), c.cy - Math.max(ch/2, 3.5), Math.max(cw, 7), Math.max(ch, 7));
    ctx.strokeStyle = "#1f2328";
    ctx.lineWidth = 1;
    ctx.strokeRect(c.cx - Math.max(cw/2, 3.5), c.cy - Math.max(ch/2, 3.5), Math.max(cw, 7), Math.max(ch, 7));
  }
}

function getCollidingPartNamesAt(ix, it) {
  const names = new Set();
  const ids = DATA.colliding_pair_ids[ix][it];
  for (const id of ids) {
    const label = DATA.pair_labels[id];
    const parts = label.split(" <-> ");
    for (const p of parts) names.add(p);
  }
  return names;
}

function showPose(cell, continuousPose = null) {
  if (!cell) return;
  const ix = Math.max(0, Math.min(nx - 1, Math.round(cell.ix)));
  const it = Math.max(0, Math.min(nt - 1, Math.round(cell.it)));
  const xVal = continuousPose ? continuousPose.xVal : xs[ix];
  const thVal = continuousPose ? continuousPose.thVal : thetas[it];

  const col = isColliding(ix, it);
  const mviol = isMarginViolated(ix, it);
  const badge = col
    ? `<span class="badge col">COLLISION</span>`
    : mviol
      ? `<span class="badge margin">WITHIN MARGIN</span>`
      : `<span class="badge safe">SAFE</span>`;

  document.getElementById("vizPoseBadge").innerHTML = badge;
  document.getElementById("xSliderVal").textContent = `${xVal.toFixed(2)} ${DATA.units.x}`;
  document.getElementById("thSliderVal").textContent = `${thVal.toFixed(1)} ${DATA.units.theta}`;
  xSlider.value = String(ix);
  thSlider.value = String(it);

  const clr = hasClearance ? DATA.clearance_grid[ix][it] : null;
  const colPairs = DATA.colliding_pair_ids[ix][it].map(id => DATA.pair_labels[id]);
  const closestId = DATA.closest_pair_ids ? DATA.closest_pair_ids[ix][it] : null;
  const closestLabel = closestId !== null ? DATA.pair_labels[closestId] : "—";

  let pairHtml = "";
  if (colPairs.length > 0) {
    pairHtml = `<div style="margin-top:8px;font-size:12px;color:#c62828;"><strong>Colliding Pairs (${colPairs.length}):</strong><ul style="margin:4px 0 0 18px;padding:0;max-height:110px;overflow-y:auto;">` +
      colPairs.slice(0, 15).map(p => `<li>${p}</li>`).join("") +
      (colPairs.length > 15 ? `<li>…and ${colPairs.length - 15} more</li>` : "") +
      `</ul></div>`;
  } else {
    const clrColor = mviol ? "#9a6700" : "#57606a";
    pairHtml = `<div style="margin-top:8px;font-size:12px;color:${clrColor};"><strong>Closest Pair:</strong> ${closestLabel}</div>`;
  }

  document.getElementById("poseInfo").innerHTML =
    `<div style="margin-bottom:6px;">${badge}</div>` +
    `<div class="kv">` +
    `<div class="k">${AX.q1_label}</div><div><strong>${xVal.toFixed(3)} ${AX.q1_unit}</strong></div>` +
    `<div class="k">${AX.q2_label}</div><div><strong>${thVal.toFixed(2)} ${AX.q2_unit}</strong></div>` +
    `<div class="k">Clearance</div><div><strong>${clr === null ? (mviol ? `< ${DATA.summary.clearance_margin} ${DATA.units.clearance}` : "—") : clr.toFixed(4) + " " + DATA.units.clearance}</strong></div>` +
    `</div>${pairHtml}`;

  if (visualizer3D) {
    visualizer3D.setPose(xVal, thVal, getCollidingPartNamesAt(ix, it));
  }
}

function stopAnimation() {
  animPlaying = false;
  animPose = null;
  if (animRaf) cancelAnimationFrame(animRaf);
  animRaf = null;
  const btn = document.getElementById("playPathBtn");
  btn.textContent = "Play path";
  btn.classList.remove("active");
}

function updatePath() {
  stopAnimation();
  const el = document.getElementById("pathInfo");
  const wpEl = document.getElementById("wpList");
  const copyBtn = document.getElementById("copyWpBtn");
  const playBtn = document.getElementById("playPathBtn");
  const pBadge = document.getElementById("pathBadge");

  wpEl.innerHTML = "";
  copyBtn.style.display = "none";
  playBtn.disabled = true;
  pBadge.innerHTML = "";

  if (!pathStart) {
    el.innerHTML = "Click a <strong>Start</strong> cell on the map.";
    return;
  }
  if (!pathGoal) {
    el.innerHTML = `Start: <strong>(${xs[pathStart.ix].toFixed(2)} ${DATA.units.x}, ${thetas[pathStart.it].toFixed(1)} ${DATA.units.theta})</strong>. Now click a <strong>Goal</strong> cell.`;
    return;
  }

  const straightOk = lineOfSight(pathStart.ix, pathStart.it, pathGoal.ix, pathGoal.it);
  minimalWaypoints = findMinimalStraightPath(pathStart, pathGoal);
  const sStr = `(${xs[pathStart.ix].toFixed(2)} ${DATA.units.x}, ${thetas[pathStart.it].toFixed(1)} ${DATA.units.theta})`;
  const gStr = `(${xs[pathGoal.ix].toFixed(2)} ${DATA.units.x}, ${thetas[pathGoal.it].toFixed(1)} ${DATA.units.theta})`;

  if (!minimalWaypoints) {
    el.innerHTML =
      `<div>Start: <strong>${sStr}</strong> → Goal: <strong>${gStr}</strong></div>` +
      `<div style="margin-top:6px;"><span class="badge col">NO COLLISION-FREE PATH</span></div>`;
    return;
  }

  const segs = Math.max(0, minimalWaypoints.length - 1);
  pBadge.innerHTML = `<span class="badge safe">${segs} straight segment${segs === 1 ? "" : "s"}</span>`;
  el.innerHTML =
    `<div>Direct line: ${straightOk ? '<span class="badge safe">SAFE</span>' : '<span class="badge col">COLLIDES</span>'}</div>` +
    `<div style="margin-top:6px;">Minimal path: <span class="badge safe">${segs} straight segment${segs === 1 ? "" : "s"}</span> ` +
    `<span class="hint">(simplified from ${rawGridPathLen} grid cells)</span></div>`;

  minimalWaypoints.forEach((wp, idx) => {
    const role = idx === 0 ? "Start" : (idx === minimalWaypoints.length - 1 ? "Goal" : `Turn ${idx}`);
    const div = document.createElement("div");
    div.className = "wp-item";
    div.style.cursor = "pointer";
    div.innerHTML = `<span><strong>#${idx} ${role}</strong></span><span>x = ${xs[wp.ix].toFixed(2)} ${DATA.units.x}, θ = ${thetas[wp.it].toFixed(1)} ${DATA.units.theta}</span>`;
    div.addEventListener("click", () => {
      lockedCell = { ix: wp.ix, it: wp.it };
      showPose(lockedCell);
      render2D();
    });
    wpEl.appendChild(div);
  });

  copyBtn.style.display = "inline-block";
  playBtn.disabled = segs === 0;
}

function samplePathAt(frac) {
  if (!minimalWaypoints || minimalWaypoints.length < 2) return null;
  const segLens = [];
  let totLen = 0;
  for (let i = 0; i < minimalWaypoints.length - 1; i++) {
    const a = minimalWaypoints[i], b = minimalWaypoints[i + 1];
    const dix = wrappedDelta(a.ix, b.ix, nx, wrapX);
    const dit = wrappedDelta(a.it, b.it, nt, wrapT);
    const d = Math.hypot(dix / Math.max(1, nx - 1), dit / Math.max(1, nt - 1));
    segLens.push(d);
    totLen += d;
  }
  const q1Span = nx > 1 ? (xs[nx - 1] - xs[0]) : 0;
  const q2Span = nt > 1 ? (thetas[nt - 1] - thetas[0]) : 0;
  let target = Math.max(0, Math.min(1, frac)) * totLen;
  for (let i = 0; i < segLens.length; i++) {
    if (target <= segLens[i] || i === segLens.length - 1) {
      const t = segLens[i] > 1e-9 ? Math.max(0, Math.min(1, target / segLens[i])) : 0;
      const a = minimalWaypoints[i], b = minimalWaypoints[i + 1];
      const dix = wrappedDelta(a.ix, b.ix, nx, wrapX);
      const dit = wrappedDelta(a.it, b.it, nt, wrapT);
      let ix = a.ix + t * dix;
      let it = a.it + t * dit;
      if (wrapX) ix = ((ix % nx) + nx) % nx;
      if (wrapT) it = ((it % nt) + nt) % nt;
      const xVal = xs[0] + (nx > 1 ? (ix / (nx - 1)) * q1Span : 0);
      const thVal = thetas[0] + (nt > 1 ? (it / (nt - 1)) * q2Span : 0);
      return { ix, it, xVal, thVal };
    }
    target -= segLens[i];
  }
  return null;
}

function tickAnimation(ts) {
  if (!animPlaying) return;
  if (!lastAnimTs) lastAnimTs = ts;
  const dt = Math.min(0.1, (ts - lastAnimTs) / 1000);
  lastAnimTs = ts;
  const durationSec = Math.max(2.5, (minimalWaypoints.length - 1) * 1.4);
  animFrac = (animFrac + dt / durationSec) % 1.0;
  animPose = samplePathAt(animFrac);
  if (animPose) {
    showPose({ ix: Math.round(animPose.ix), it: Math.round(animPose.it) }, animPose);
    render2D();
  }
  animRaf = requestAnimationFrame(tickAnimation);
}

// =============================================================================
// Lightweight Zero-Dependency WebGL1 3D Robot Visualizer
// =============================================================================
function createWebGLVisualizer(glCanvas, vizData) {
  if (!vizData) {
    document.getElementById("vizCard").style.display = "none";
    return null;
  }
  const gl = glCanvas.getContext("webgl", { antialias: true, alpha: true });
  if (!gl) {
    const wrap = glCanvas.parentElement;
    const msg = document.createElement("div");
    msg.className = "hint";
    msg.textContent = "WebGL is unavailable in this browser.";
    wrap.replaceChild(msg, glCanvas);
    return null;
  }

  function decodeB64(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes.buffer;
  }

  // Unroll indexed triangles to flat-shaded vertex arrays so crisp CAD edges shade cleanly
  function buildGroupMesh(gData) {
    if (!gData || gData.f_count === 0) return null;
    const qv = new Uint16Array(decodeB64(gData.v_b64));
    const idx = gData.index_type === "u16"
      ? new Uint16Array(decodeB64(gData.f_b64))
      : new Uint32Array(decodeB64(gData.f_b64));

    const bmin = gData.bbox_min, bmax = gData.bbox_max;
    const sx = (bmax[0] - bmin[0]) / 65535.0;
    const sy = (bmax[1] - bmin[1]) / 65535.0;
    const sz = (bmax[2] - bmin[2]) / 65535.0;

    const vCount = gData.v_count;
    const vx = new Float32Array(vCount);
    const vy = new Float32Array(vCount);
    const vz = new Float32Array(vCount);
    for (let i = 0; i < vCount; i++) {
      vx[i] = bmin[0] + qv[i * 3] * sx;
      vy[i] = bmin[1] + qv[i * 3 + 1] * sy;
      vz[i] = bmin[2] + qv[i * 3 + 2] * sz;
    }

    const fCount = gData.f_count;
    const pos = new Float32Array(fCount * 9);
    const nrm = new Float32Array(fCount * 9);

    for (let f = 0; f < fCount; f++) {
      const i0 = idx[f * 3], i1 = idx[f * 3 + 1], i2 = idx[f * 3 + 2];
      const x0 = vx[i0], y0 = vy[i0], z0 = vz[i0];
      const x1 = vx[i1], y1 = vy[i1], z1 = vz[i1];
      const x2 = vx[i2], y2 = vy[i2], z2 = vz[i2];

      const e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
      const e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
      let nx_ = e1y * e2z - e1z * e2y;
      let ny_ = e1z * e2x - e1x * e2z;
      let nz_ = e1x * e2y - e1y * e2x;
      const nl = Math.hypot(nx_, ny_, nz_) || 1.0;
      nx_ /= nl; ny_ /= nl; nz_ /= nl;

      const o = f * 9;
      pos[o] = x0; pos[o + 1] = y0; pos[o + 2] = z0;
      pos[o + 3] = x1; pos[o + 4] = y1; pos[o + 5] = z1;
      pos[o + 6] = x2; pos[o + 7] = y2; pos[o + 8] = z2;

      nrm[o] = nx_; nrm[o + 1] = ny_; nrm[o + 2] = nz_;
      nrm[o + 3] = nx_; nrm[o + 4] = ny_; nrm[o + 5] = nz_;
      nrm[o + 6] = nx_; nrm[o + 7] = ny_; nrm[o + 8] = nz_;
    }

    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);

    const nrmBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nrmBuf);
    gl.bufferData(gl.ARRAY_BUFFER, nrm, gl.STATIC_DRAW);

    const partMap = new Map();
    for (const [name, firstTri, triCount] of gData.parts) {
      partMap.set(name, [firstTri * 3, triCount * 3]);
    }
    return { posBuf, nrmBuf, vertCount: fCount * 3, partMap };
  }

  const vsSrc = `
    attribute vec3 aPos;
    attribute vec3 aNrm;
    uniform mat4 uProj;
    uniform mat4 uView;
    uniform mat4 uModel;
    varying vec3 vNrm;
    void main() {
      vec4 wp = uModel * vec4(aPos, 1.0);
      vNrm = normalize(mat3(uModel) * aNrm);
      gl_Position = uProj * uView * wp;
    }
  `;
  const fsSrc = `
    precision mediump float;
    varying vec3 vNrm;
    uniform vec3 uColor;
    uniform float uAlpha;
    void main() {
      vec3 n = normalize(vNrm);
      vec3 l1 = normalize(vec3(0.55, 0.35, 0.80));
      vec3 l2 = normalize(vec3(-0.6, -0.4, 0.3));
      float d1 = abs(dot(n, l1));
      float d2 = abs(dot(n, l2));
      float shade = 0.28 + 0.56 * d1 + 0.20 * d2;
      gl_FragColor = vec4(uColor * shade, uAlpha);
    }
  `;

  function compileShader(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    return sh;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, compileShader(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compileShader(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  gl.useProgram(prog);

  const aPos = gl.getAttribLocation(prog, "aPos");
  const aNrm = gl.getAttribLocation(prog, "aNrm");
  const uProj = gl.getUniformLocation(prog, "uProj");
  const uView = gl.getUniformLocation(prog, "uView");
  const uModel = gl.getUniformLocation(prog, "uModel");
  const uColor = gl.getUniformLocation(prog, "uColor");
  const uAlpha = gl.getUniformLocation(prog, "uAlpha");

  // Simple line shader for floor reference grid
  const lvs = `attribute vec3 aPos; uniform mat4 uProj; uniform mat4 uView; void main() { gl_Position = uProj * uView * vec4(aPos, 1.0); }`;
  const lfs = `precision mediump float; uniform vec4 uCol; void main() { gl_FragColor = uCol; }`;
  const lprog = gl.createProgram();
  gl.attachShader(lprog, compileShader(gl.VERTEX_SHADER, lvs));
  gl.attachShader(lprog, compileShader(gl.FRAGMENT_SHADER, lfs));
  gl.linkProgram(lprog);

  const smin = vizData.scene_min, smax = vizData.scene_max;
  const center0 = [(smin[0] + smax[0]) / 2, (smin[1] + smax[1]) / 2, (smin[2] + smax[2]) / 2];
  const diag = Math.max(0.5, Math.hypot(smax[0] - smin[0], smax[1] - smin[1], smax[2] - smin[2]));

  // Floor grid at scene_min.z
  const gridVerts = [];
  const gHalf = Math.ceil(diag);
  const gStep = Math.max(0.1, Math.round(diag * 2) / 20);
  const gz = smin[2];
  for (let v = -gHalf; v <= gHalf + 1e-6; v += gStep) {
    gridVerts.push(center0[0] + v, center0[1] - gHalf, gz, center0[0] + v, center0[1] + gHalf, gz);
    gridVerts.push(center0[0] - gHalf, center0[1] + v, gz, center0[0] + gHalf, center0[1] + v, gz);
  }
  const gridBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gridVerts), gl.STATIC_DRAW);

  const meshes = {
    static: buildGroupMesh(vizData.groups.static),
    elevator: buildGroupMesh(vizData.groups.elevator),
    arm: buildGroupMesh(vizData.groups.arm),
  };

  // Column-major 4x4 matrix helpers for WebGL
  function mat4Identity() {
    return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  }
  function mat4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c*4 + r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
      }
    }
    return o;
  }
  function mat4Translate(tx, ty, tz) {
    return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, tx,ty,tz,1]);
  }
  function mat4RotateAxisPoint(axis, angle, pt) {
    const [ux, uy, uz] = axis;
    const c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
    const r = new Float32Array([
      t*ux*ux + c,      t*ux*uy + s*uz,  t*ux*uz - s*uy, 0,
      t*ux*uy - s*uz,   t*uy*uy + c,     t*uy*uz + s*ux, 0,
      t*ux*uz + s*uy,   t*uy*uz - s*ux,  t*uz*uz + c,    0,
      0,                0,               0,              1,
    ]);
    return mat4Mul(mat4Translate(pt[0], pt[1], pt[2]), mat4Mul(r, mat4Translate(-pt[0], -pt[1], -pt[2])));
  }
  function mat4Perspective(fovy, aspect, near, far) {
    const f = 1.0 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, (2 * far * near) * nf, 0,
    ]);
  }
  function mat4LookAt(eye, tgt, up) {
    let fx = tgt[0] - eye[0], fy = tgt[1] - eye[1], fz = tgt[2] - eye[2];
    let fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;
    let sx = fy * up[2] - fz * up[1], sy = fz * up[0] - fx * up[2], sz = fx * up[1] - fy * up[0];
    let sl = Math.hypot(sx, sy, sz) || 1;
    sx /= sl; sy /= sl; sz /= sl;
    const ux = sy * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy * fx;
    return new Float32Array([
      sx, ux, -fx, 0,
      sy, uy, -fy, 0,
      sz, uz, -fz, 0,
      -(sx*eye[0] + sy*eye[1] + sz*eye[2]),
      -(ux*eye[0] + uy*eye[1] + uz*eye[2]),
      (fx*eye[0] + fy*eye[1] + fz*eye[2]),
      1,
    ]);
  }

  let camAz = 0.65, camEl = 0.32, camDist = diag * 1.45;
  let camTarget = center0.slice();
  let curElevMat = mat4Identity();
  let curArmMat = mat4Identity();
  let curCollidingNames = new Set();

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(glCanvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(glCanvas.clientHeight * dpr));
    if (glCanvas.width !== w || glCanvas.height !== h) {
      glCanvas.width = w;
      glCanvas.height = h;
    }
    gl.viewport(0, 0, glCanvas.width, glCanvas.height);
  }

  function draw() {
    resize();
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const aspect = glCanvas.width / Math.max(1, glCanvas.height);
    const proj = mat4Perspective(Math.PI / 4, aspect, diag * 0.01, diag * 20);
    const ce = Math.cos(camEl), se = Math.sin(camEl);
    const eye = [
      camTarget[0] + camDist * ce * Math.cos(camAz),
      camTarget[1] + camDist * ce * Math.sin(camAz),
      camTarget[2] + camDist * se,
    ];
    const up = Math.abs(se) > 0.99 ? [0, 1, 0] : [0, 0, 1];
    const view = mat4LookAt(eye, camTarget, up);

    // Draw floor grid
    gl.useProgram(lprog);
    gl.uniformMatrix4fv(gl.getUniformLocation(lprog, "uProj"), false, proj);
    gl.uniformMatrix4fv(gl.getUniformLocation(lprog, "uView"), false, view);
    gl.uniform4f(gl.getUniformLocation(lprog, "uCol"), 0.62, 0.67, 0.74, 0.55);
    const laPos = gl.getAttribLocation(lprog, "aPos");
    gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf);
    gl.enableVertexAttribArray(laPos);
    gl.vertexAttribPointer(laPos, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.LINES, 0, gridVerts.length / 3);

    // Draw robot groups
    gl.useProgram(prog);
    gl.uniformMatrix4fv(uProj, false, proj);
    gl.uniformMatrix4fv(uView, false, view);

    const groupStyles = [
      ["static", mat4Identity(), [0.56, 0.60, 0.66]],
      ["elevator", curElevMat, [0.12, 0.42, 0.84]],
      ["arm", curArmMat, [0.12, 0.62, 0.33]],
    ];

    for (const [gName, modelMat, rgb] of groupStyles) {
      const m = meshes[gName];
      if (!m) continue;
      gl.uniformMatrix4fv(uModel, false, modelMat);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.posBuf);
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.nrmBuf);
      gl.enableVertexAttribArray(aNrm);
      gl.vertexAttribPointer(aNrm, 3, gl.FLOAT, false, 0, 0);

      // Draw full group in base color first
      gl.uniform3f(uColor, rgb[0], rgb[1], rgb[2]);
      gl.uniform1f(uAlpha, 1.0);
      gl.drawArrays(gl.TRIANGLES, 0, m.vertCount);

      // Overlay any colliding parts in bright crimson red using polygon offset
      if (curCollidingNames.size > 0) {
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(-1.5, -1.5);
        gl.uniform3f(uColor, 0.85, 0.18, 0.13);
        for (const cname of curCollidingNames) {
          const span = m.partMap.get(cname);
          if (span) gl.drawArrays(gl.TRIANGLES, span[0], span[1]);
        }
        gl.disable(gl.POLYGON_OFFSET_FILL);
      }
    }
  }

  const kin = vizData.kinematics;
  function jointMatrix(jSpec, qUser) {
    const qSi = qUser * jSpec.to_si;
    const dq = (jSpec.invert ? -1 : 1) * (qSi - jSpec.initial_si);
    if (jSpec.kind === "prismatic") {
      return mat4Translate(dq * jSpec.axis[0], dq * jSpec.axis[1], dq * jSpec.axis[2]);
    }
    return mat4RotateAxisPoint(jSpec.axis, dq, jSpec.pivot);
  }
  function setPose(q1User, q2User, collidingNames) {
    const t1 = jointMatrix(kin.joint1, q1User);
    const t2 = jointMatrix(kin.joint2, q2User);
    curElevMat = t1;
    curArmMat = (kin.topology === "parallel") ? t2 : mat4Mul(t1, t2);
    curCollidingNames = collidingNames || new Set();
    draw();
  }

  // Orbit / pan / zoom controls
  let dragMode = null, lastX = 0, lastY = 0;
  glCanvas.addEventListener("contextmenu", (e) => e.preventDefault());
  glCanvas.addEventListener("mousedown", (e) => {
    dragMode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
    lastX = e.clientX; lastY = e.clientY;
  });
  window.addEventListener("mouseup", () => { dragMode = null; });
  window.addEventListener("mousemove", (e) => {
    if (!dragMode) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (dragMode === "orbit") {
      camAz -= dx * 0.008;
      camEl = Math.max(-1.52, Math.min(1.52, camEl + dy * 0.008));
    } else {
      const scale = camDist * 0.0018;
      const rx = -Math.sin(camAz), ry = Math.cos(camAz);
      camTarget[0] -= dx * scale * rx;
      camTarget[1] -= dx * scale * ry;
      camTarget[2] += dy * scale;
    }
    draw();
  });
  glCanvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    camDist = Math.max(diag * 0.3, Math.min(diag * 6, camDist * (1 + Math.sign(e.deltaY) * 0.1)));
    draw();
  }, { passive: false });

  document.querySelectorAll("[data-view]").forEach(btn => {
    btn.addEventListener("click", () => {
      const v = btn.getAttribute("data-view");
      camTarget = center0.slice();
      camDist = diag * 1.45;
      if (v === "iso") { camAz = 0.65; camEl = 0.32; }
      else if (v === "side") { camAz = 0.0; camEl = 0.02; }
      else if (v === "front") { camAz = Math.PI / 2; camEl = 0.02; }
      else if (v === "top") { camAz = 0.0; camEl = 1.50; }
      draw();
    });
  });
  window.addEventListener("resize", draw);

  return { setPose, draw };
}

const visualizer3D = createWebGLVisualizer(document.getElementById("glCanvas"), VIZ);

// =============================================================================
// Event Wiring
// =============================================================================
function canvasEventToCell(e) {
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  if (sx < PAD.left || sx > PAD.left + plotW || sy < PAD.top || sy > PAD.top + plotH) return null;
  const it = Math.min(nt - 1, Math.max(0, Math.floor(((sx - PAD.left) / plotW) * nt)));
  const ix = Math.min(nx - 1, Math.max(0, nx - 1 - Math.floor(((sy - PAD.top) / plotH) * nx)));
  return { ix, it };
}

if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(() => { render2D(); }).observe(canvas);
}
window.addEventListener("resize", () => { render2D(); });

canvas.addEventListener("mousemove", (e) => {
  if (animPlaying) return;
  hoverCell = canvasEventToCell(e);
  if (hoverCell) showPose(hoverCell);
  render2D();
});

canvas.addEventListener("mouseleave", () => {
  if (animPlaying) return;
  hoverCell = null;
  if (lockedCell) showPose(lockedCell);
  render2D();
});

canvas.addEventListener("click", (e) => {
  const cell = canvasEventToCell(e);
  if (!cell) return;
  if (pathMode) {
    if (!pathStart || pathGoal) {
      pathStart = cell;
      pathGoal = null;
      minimalWaypoints = null;
    } else {
      pathGoal = cell;
    }
    lockedCell = cell;
    updatePath();
    showPose(cell);
  } else {
    stopAnimation();
    lockedCell = cell;
    showPose(cell);
  }
  render2D();
});

xSlider.addEventListener("input", () => {
  stopAnimation();
  lockedCell = { ix: parseInt(xSlider.value, 10), it: parseInt(thSlider.value, 10) };
  showPose(lockedCell);
  render2D();
});
thSlider.addEventListener("input", () => {
  stopAnimation();
  lockedCell = { ix: parseInt(xSlider.value, 10), it: parseInt(thSlider.value, 10) };
  showPose(lockedCell);
  render2D();
});

marginSlider.addEventListener("input", () => {
  liveMargin = parseFloat(marginSlider.value);
  marginValue.textContent = liveMargin.toFixed(3);
  heatmapDirty = true;
  if (pathStart && pathGoal) updatePath();
  showPose(hoverCell || lockedCell);
  render2D();
});

document.getElementById("pathModeBtn").addEventListener("click", (e) => {
  pathMode = !pathMode;
  e.target.textContent = pathMode ? "Path planner: On" : "Path planner: Off";
  e.target.classList.toggle("active", pathMode);
  if (pathMode && !pathStart) updatePath();
});

document.getElementById("playPathBtn").addEventListener("click", (e) => {
  if (!minimalWaypoints || minimalWaypoints.length < 2) return;
  if (animPlaying) {
    stopAnimation();
    showPose(lockedCell);
    render2D();
  } else {
    animPlaying = true;
    animFrac = 0;
    lastAnimTs = 0;
    e.target.textContent = "Pause";
    e.target.classList.add("active");
    animRaf = requestAnimationFrame(tickAnimation);
  }
});

document.getElementById("clearPathBtn").addEventListener("click", () => {
  stopAnimation();
  pathStart = null;
  pathGoal = null;
  minimalWaypoints = null;
  document.getElementById("pathInfo").innerHTML = "Path cleared.";
  document.getElementById("wpList").innerHTML = "";
  document.getElementById("copyWpBtn").style.display = "none";
  document.getElementById("playPathBtn").disabled = true;
  document.getElementById("pathBadge").innerHTML = "";
  render2D();
});

document.getElementById("copyWpBtn").addEventListener("click", () => {
  if (!minimalWaypoints) return;
  const arr = minimalWaypoints.map(w => ({
    x: Number(xs[w.ix].toFixed(4)),
    theta: Number(thetas[w.it].toFixed(3)),
  }));
  const txt = JSON.stringify({ units: { x: DATA.units.x, theta: DATA.units.theta }, waypoints: arr }, null, 2);
  navigator.clipboard.writeText(txt).then(() => {
    const btn = document.getElementById("copyWpBtn");
    btn.textContent = "Copied!";
    setTimeout(() => { btn.textContent = "Copy JSON"; }, 1200);
  });
});

const clearFilterBtn = document.getElementById("clearFilterBtn");
clearFilterBtn.addEventListener("click", () => {
  filterPairId = null;
  clearFilterBtn.style.display = "none";
  document.querySelectorAll(".pair-item").forEach(el => el.classList.remove("selected"));
  heatmapDirty = true;
  if (pathStart && pathGoal) updatePath();
  render2D();
});

const pairListEl = document.getElementById("pairList");
if (DATA.top_colliding_pairs.length === 0) {
  pairListEl.innerHTML = `<div class="hint">No collisions detected across the swept range!</div>`;
} else {
  for (const item of DATA.top_colliding_pairs.slice(0, 25)) {
    const div = document.createElement("div");
    div.className = "pair-item";
    div.innerHTML = `<span>${item.pair}</span><strong>${(item.fraction * 100).toFixed(1)}%</strong>`;
    div.addEventListener("click", () => {
      if (filterPairId === item.pair_id) {
        filterPairId = null;
        div.classList.remove("selected");
        clearFilterBtn.style.display = "none";
      } else {
        filterPairId = item.pair_id;
        document.querySelectorAll(".pair-item").forEach(el => el.classList.remove("selected"));
        div.classList.add("selected");
        clearFilterBtn.style.display = "inline-block";
      }
      heatmapDirty = true;
      if (pathStart && pathGoal) updatePath();
      render2D();
    });
    pairListEl.appendChild(div);
  }
}

function _downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

document.getElementById("dlPngBtn").addEventListener("click", () => {
  if (heatmapDirty) rebuildHeatmapLayer();
  const W = 1280, H = 800;
  const pad = { left: 86, right: 32, top: 58, bottom: 76 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d");

  g.fillStyle = "#ffffff";
  g.fillRect(0, 0, W, H);
  g.imageSmoothingEnabled = false;
  g.drawImage(heatmapOffscreen, pad.left, pad.top, pw, ph);
  g.strokeStyle = "#c4cbd2";
  g.lineWidth = 1.5;
  g.strokeRect(pad.left + 0.5, pad.top + 0.5, pw - 1, ph - 1);

  let col = 0, marg = 0, safe = 0;
  for (let ix = 0; ix < nx; ix++) {
    for (let it = 0; it < nt; it++) {
      if (isColliding(ix, it)) col++;
      else if (isMarginViolated(ix, it)) marg++;
      else safe++;
    }
  }
  const tot = Math.max(1, nx * nt);
  g.fillStyle = "#1f2328";
  g.font = "600 18px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  g.textAlign = "left";
  g.fillText(`2-DOF Configuration Space (${nx}×${nt})`, pad.left, 28);
  g.fillStyle = "#57606a";
  g.font = "13px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  const margTxt = marg > 0 ? `  ·  Margin (<${liveMargin.toFixed(2)} ${DATA.units.clearance}): ${(100 * marg / tot).toFixed(1)}%` : "";
  g.fillText(`Safe: ${(100 * safe / tot).toFixed(1)}%${margTxt}  ·  Colliding: ${(100 * col / tot).toFixed(1)}%`, pad.left, 47);

  const legItems = [["#2da44e", "Safe"], ["#d4a72c", "Margin"], ["#cf222e", "Collision"]];
  let lx = W - pad.right;
  g.font = "12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  for (let i = legItems.length - 1; i >= 0; i--) {
    const [colHex, lbl] = legItems[i];
    lx -= g.measureText(lbl).width;
    g.fillStyle = "#57606a"; g.textAlign = "left"; g.fillText(lbl, lx, 44);
    lx -= 16; g.fillStyle = colHex; g.fillRect(lx, 34, 11, 11); lx -= 14;
  }

  g.fillStyle = "#57606a"; g.strokeStyle = "#c4cbd2"; g.lineWidth = 1;
  g.font = "12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  g.textAlign = "center";
  const xTicks = Math.min(9, nt);
  for (let i = 0; i < xTicks; i++) {
    const it = Math.round(i * (nt - 1) / Math.max(1, xTicks - 1));
    const px = pad.left + (it + 0.5) * (pw / nt);
    g.beginPath(); g.moveTo(px, pad.top + ph); g.lineTo(px, pad.top + ph + 6); g.stroke();
    g.fillText(thetas[it].toFixed(0), px, pad.top + ph + 22);
  }
  g.fillStyle = "#1f2328";
  g.font = "600 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  g.fillText(`${AX.q2_label} (${AX.q2_unit}, Δ=${fmtStep(q2StepVal)}${wrapT ? ", wrap" : ""})`, pad.left + pw / 2, H - 18);

  g.fillStyle = "#57606a";
  g.font = "12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  g.textAlign = "right";
  const yTicks = Math.min(7, nx);
  for (let i = 0; i < yTicks; i++) {
    const ix = Math.round(i * (nx - 1) / Math.max(1, yTicks - 1));
    const py = pad.top + (nx - 1 - ix + 0.5) * (ph / nx);
    g.beginPath(); g.moveTo(pad.left - 6, py); g.lineTo(pad.left, py); g.stroke();
    g.fillText(xs[ix].toFixed(1), pad.left - 10, py + 4);
  }
  g.save();
  g.translate(22, pad.top + ph / 2);
  g.rotate(-Math.PI / 2);
  g.fillStyle = "#1f2328";
  g.font = "600 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  g.textAlign = "center";
  g.fillText(`${AX.q1_label} (${AX.q1_unit}, Δ=${fmtStep(q1StepVal)}${wrapX ? ", wrap" : ""})`, 0, 0);
  g.restore();

  if (minimalWaypoints && minimalWaypoints.length > 1) {
    const ptXY = (ix, it) => ({
      cx: pad.left + (it + 0.5) * (pw / nt),
      cy: pad.top + (nx - 1 - ix + 0.5) * (ph / nx),
    });
    g.strokeStyle = "#ffffff"; g.lineWidth = 6; g.lineJoin = "round";
    traceWrappedPolyline(g, minimalWaypoints, ptXY);
    g.stroke();
    g.strokeStyle = "#1659b5"; g.lineWidth = 3;
    g.stroke();
    minimalWaypoints.forEach((w, i) => {
      const p = ptXY(w.ix, w.it);
      const isEnd = i === 0 || i === minimalWaypoints.length - 1;
      g.fillStyle = i === 0 ? "#1659b5" : (i === minimalWaypoints.length - 1 ? "#1f2328" : "#ffffff");
      g.strokeStyle = "#1659b5"; g.lineWidth = 2;
      g.beginPath(); g.arc(p.cx, p.cy, isEnd ? 8 : 6.5, 0, Math.PI * 2); g.fill(); g.stroke();
    });
  }

  c.toBlob((blob) => { if (blob) _downloadBlob(blob, "interference_map.png"); }, "image/png");
});

document.getElementById("dlCsvBtn").addEventListener("click", () => {
  const rows = [`q1_${AX.q1_unit},q2_${AX.q2_unit},colliding,margin_violation,clearance_${DATA.units.clearance},colliding_pairs`];
  for (let ix = 0; ix < nx; ix++) {
    const q1 = xs[ix];
    const clrRow = hasClearance ? DATA.clearance_grid[ix] : null;
    const pairRow = DATA.colliding_pair_ids[ix];
    for (let it = 0; it < nt; it++) {
      const col = isColliding(ix, it) ? 1 : 0;
      const marg = isMarginViolated(ix, it) ? 1 : 0;
      const clr = (clrRow && clrRow[it] !== null && clrRow[it] !== undefined) ? clrRow[it] : "";
      const pairs = pairRow[it].map(id => DATA.pair_labels[id]).join("; ").replace(/"/g, '""');
      rows.push(`${q1},${thetas[it]},${col},${marg},${clr},"${pairs}"`);
    }
  }
  _downloadBlob(new Blob([rows.join("\n") + "\n"], { type: "text/csv;charset=utf-8" }), "interference_map.csv");
});

document.getElementById("dlJsonBtn").addEventListener("click", () => {
  _downloadBlob(
    new Blob([JSON.stringify(DATA, null, 2)], { type: "application/json;charset=utf-8" }),
    "interference_map.json"
  );
});

function exportViewerCode(lang) {
  const q1Min = xs[0], q1Max = xs[nx - 1];
  const q2Min = thetas[0], q2Max = thetas[nt - 1];
  const q1Step = nx > 1 ? Number((Math.abs(q1Max - q1Min) / (nx - 1)).toFixed(6)) : 0;
  const q2Step = nt > 1 ? Number((Math.abs(q2Max - q2Min) / (nt - 1)).toFixed(6)) : 0;

  const boolRows = [];
  for (let ix = 0; ix < nx; ix++) {
    const row = [];
    for (let it = 0; it < nt; it++) row.push(isUnsafe(ix, it));
    boolRows.push(row);
  }

  if (lang === "java") {
    const rowsTxt = boolRows.map(r => `        {${r.map(b => b ? "true" : "false").join(", ")}}`).join(",\n");
    const src =
`// Generated by Interference Checker
// Axis 0 (rows): ${AX.q1_label} [${q1Min} .. ${q1Max}] ${AX.q1_unit} (step = ${q1Step}, N = ${nx}, wrap = ${wrapX})
// Axis 1 (cols): ${AX.q2_label} [${q2Min} .. ${q2Max}] ${AX.q2_unit} (step = ${q2Step}, N = ${nt}, wrap = ${wrapT})
// true = collision or within clearance margin, false = safe
public final class InterferenceMap {
    public static final double Q1_MIN = ${q1Min};
    public static final double Q1_MAX = ${q1Max};
    public static final double Q1_STEP = ${q1Step};
    public static final boolean Q1_WRAP = ${wrapX};
    public static final double Q2_MIN = ${q2Min};
    public static final double Q2_MAX = ${q2Max};
    public static final double Q2_STEP = ${q2Step};
    public static final boolean Q2_WRAP = ${wrapT};

    public static final boolean[][] COLLISION_MAP = {
${rowsTxt}
    };
}
`;
    _downloadBlob(new Blob([src], { type: "text/x-java-source;charset=utf-8" }), "InterferenceMap.java");
  } else if (lang === "cpp") {
    const rowsTxt = boolRows.map(r => `    {{${r.map(b => b ? "true" : "false").join(", ")}}}`).join(",\n");
    const src =
`#pragma once
// Generated by Interference Checker
// Axis 0 (rows): ${AX.q1_label} [${q1Min} .. ${q1Max}] ${AX.q1_unit} (step = ${q1Step}, N = ${nx}, wrap = ${wrapX})
// Axis 1 (cols): ${AX.q2_label} [${q2Min} .. ${q2Max}] ${AX.q2_unit} (step = ${q2Step}, N = ${nt}, wrap = ${wrapT})
// true = collision or within clearance margin, false = safe
#include <array>

namespace interference_map {
inline constexpr double kQ1Min = ${q1Min};
inline constexpr double kQ1Max = ${q1Max};
inline constexpr double kQ1Step = ${q1Step};
inline constexpr bool kQ1Wrap = ${wrapX};
inline constexpr double kQ2Min = ${q2Min};
inline constexpr double kQ2Max = ${q2Max};
inline constexpr double kQ2Step = ${q2Step};
inline constexpr bool kQ2Wrap = ${wrapT};

inline constexpr std::array<std::array<bool, ${nt}>, ${nx}> kCollisionMap = {{
${rowsTxt}
}};
}  // namespace interference_map
`;
    _downloadBlob(new Blob([src], { type: "text/x-c++hdr;charset=utf-8" }), "interference_map.hpp");
  } else {
    const rowsTxt = boolRows.map(r => `    [${r.map(b => b ? "True" : "False").join(", ")}]`).join(",\n");
    const src =
`# Generated by Interference Checker
# Axis 0 (rows): ${AX.q1_label} [${q1Min} .. ${q1Max}] ${AX.q1_unit} (step = ${q1Step}, N = ${nx}, wrap = ${wrapX})
# Axis 1 (cols): ${AX.q2_label} [${q2Min} .. ${q2Max}] ${AX.q2_unit} (step = ${q2Step}, N = ${nt}, wrap = ${wrapT})
# True = collision or within clearance margin, False = safe

Q1_MIN = ${q1Min}
Q1_MAX = ${q1Max}
Q1_STEP = ${q1Step}
Q1_WRAP = ${wrapX ? "True" : "False"}
Q2_MIN = ${q2Min}
Q2_MAX = ${q2Max}
Q2_STEP = ${q2Step}
Q2_WRAP = ${wrapT ? "True" : "False"}

COLLISION_MAP: list[list[bool]] = [
${rowsTxt}
]
`;
    _downloadBlob(new Blob([src], { type: "text/x-python;charset=utf-8" }), "interference_map.py");
  }
}

document.getElementById("dlJavaBtn").addEventListener("click", () => exportViewerCode("java"));
document.getElementById("dlCppBtn").addEventListener("click", () => exportViewerCode("cpp"));
document.getElementById("dlPyBtn").addEventListener("click", () => exportViewerCode("python"));

showPose(lockedCell);
render2D();
</script>
</body>
</html>
"""


_LOGO_SVG_PATH = Path(__file__).parent / "assets" / "logo.svg"


def _logo_data_uri() -> str:
    if _LOGO_SVG_PATH.is_file():
        b64 = base64.b64encode(_LOGO_SVG_PATH.read_bytes()).decode("ascii")
        return f"data:image/svg+xml;base64,{b64}"
    return ""


def render_html_viewer(payload_json: str, viz_json: str) -> str:
    """Render the self-contained interactive 2D + 3D HTML viewer."""
    return (
        _HTML_TEMPLATE.replace("__LOGO_DATA_URI__", _logo_data_uri())
        .replace("__PAYLOAD_JSON__", payload_json)
        .replace("__VIZ_JSON__", viz_json)
    )


def write_html(
    result: SweepResult,
    units: UnitsConfig,
    path: str | Path,
    *,
    model: RobotModel | None = None,
    ignore_parts: list[str] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    kin = model.kinematics if model is not None else None
    payload = build_json_payload(result, units, kinematics=kin)
    viz_payload = (
        build_visualizer_payload(model, units, ignore_parts=ignore_parts)
        if model is not None
        else None
    )
    html = render_html_viewer(
        json.dumps(payload, separators=(",", ":")),
        json.dumps(viz_payload, separators=(",", ":")),
    )
    out.write_text(html, encoding="utf-8")
    return out


def export_all_outputs(
    result: SweepResult,
    units: UnitsConfig,
    output_dir: str | Path,
    prefix: str = "collision_map",
    *,
    model: RobotModel | None = None,
    ignore_parts: list[str] | None = None,
    do_png: bool = True,
    do_html: bool = True,
    do_csv: bool = True,
    do_json: bool = True,
) -> dict[str, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kin = model.kinematics if model is not None else None
    written: dict[str, Path] = {}
    if do_png:
        written["png"] = write_png(result, units, out_dir / f"{prefix}.png", kinematics=kin)
    if do_html:
        written["html"] = write_html(
            result,
            units,
            out_dir / f"{prefix}.html",
            model=model,
            ignore_parts=ignore_parts,
        )
    if do_csv:
        written["csv"] = write_csv(result, units, out_dir / f"{prefix}.csv", kinematics=kin)
    if do_json:
        written["json"] = write_json(result, units, out_dir / f"{prefix}.json", kinematics=kin)
    return written
