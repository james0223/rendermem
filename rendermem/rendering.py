"""Camera geometry and image perturbations for AI2-THOR."""

import numpy as np
from typing import Dict, List, Tuple
import math


def _to_xyz_array(points):
    if len(points) == 0:
        raise ValueError("Empty points.")
    p0 = points[0]
    if isinstance(p0, dict):
        return np.array([[p["x"], p["y"], p["z"]] for p in points], dtype=np.float64)
    return np.array(points, dtype=np.float64).reshape(-1, 3)


def get_obj_sphere(
    bounding_box,
    std=0.0,
    seed=None,
    radius_noise=True,
    min_radius=1e-6,
):
    """
    Compute AABB-based sphere and optionally inject relative noise.

    Args:
        bounding_box: 8 corner points
        std: relative noise strength (0.0 = no noise)
               center std = alpha * radius
        seed: random seed for reproducibility
        radius_noise: whether to perturb radius multiplicatively
        min_radius: safety lower bound

    Returns:
        {"center": np.ndarray(3,), "radius": float}
    """

    P = _to_xyz_array(bounding_box)
    if P.shape[0] != 8:
        raise ValueError(f"Expected 8 corners, got {P.shape[0]}.")

    # Base sphere
    c = P.mean(axis=0)
    r = float(np.linalg.norm(P - c[None, :], axis=1).max())

    if std > 0.0:
        rng = np.random.default_rng(seed)

        sigma = std * r
        c = c + rng.normal(0.0, sigma, size=(3,))

        if radius_noise:
            r = r * (1.0 + float(rng.normal(0.0, std)))
            r = max(min_radius, r)

    return {"center": c, "radius": float(r)}


def get_cam_sphere(target_obj_spheres_list, cam_scale):
    if len(target_obj_spheres_list) == 0:
        raise ValueError("No object spheres provided.")
    c = np.array(target_obj_spheres_list[0]["center"], dtype=np.float64).reshape(3)
    R = float(target_obj_spheres_list[0]["radius"])
    for s in target_obj_spheres_list[1:]:
        ci = np.array(s["center"], dtype=np.float64).reshape(3)
        ri = float(s["radius"])
        dvec = ci - c
        d = float(np.linalg.norm(dvec))
        if d + ri <= R:
            continue
        if d + R <= ri:
            c, R = ci, ri
            continue
        newR = 0.5 * (R + d + ri)
        if d > 1e-12:
            c = c + dvec * ((newR - R) / d)
        R = newR * cam_scale
    return {"center": c, "radius": float(R)}


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        raise ValueError("Cannot normalize near-zero vector.")
    return v / n


def _rad(deg: float) -> float:
    return deg * math.pi / 180.0


def _deg(rad: float) -> float:
    return rad * 180.0 / math.pi


def _basis_from_axes(
    right: Tuple[float, float, float],
    up: Tuple[float, float, float],
    forward: Tuple[float, float, float],
):
    u = _normalize(np.array(up, dtype=np.float64))
    f = np.array(forward, dtype=np.float64)

    # Orthonormalize forward against up. If forward is (near) parallel to up — e.g. a z-up
    # scene with the default forward=(0,0,1) — the projection is ~zero and can't define a
    # frame. Fall back to `right`, then to any world axis not parallel to up.
    f = f - u * float(np.dot(f, u))
    if np.linalg.norm(f) < 1e-9:
        for cand in (right, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            c = np.array(cand, dtype=np.float64)
            c = c - u * float(np.dot(c, u))
            if np.linalg.norm(c) >= 1e-9:
                f = c
                break
    f = _normalize(f)
    r = _normalize(np.cross(u, f))
    u = _normalize(np.cross(f, r))
    return r, u, f


def lookat_rotation_aithor_stable(cam_pos: np.ndarray, target: np.ndarray, world_up: np.ndarray):
    """
    Returns AI2-THOR Euler degrees: x=pitch, y=yaw, z=roll
    Stabilizes roll with a fixed world_up.
    """
    cam_pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up = _normalize(np.asarray(world_up, dtype=np.float64).reshape(3))

    f = _normalize(target - cam_pos)  # forward

    # avoid singularity when forward ~ up
    if abs(float(np.dot(f, up))) > 0.999:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    r = _normalize(np.cross(up, f))
    u = np.cross(f, r)

    # columns: right, up, forward
    R = np.stack([r, u, f], axis=1)

    yaw = math.atan2(R[0, 2], R[2, 2])
    pitch = -math.asin(max(-1.0, min(1.0, R[1, 2])))
    roll = math.atan2(R[1, 0], R[1, 1])

    return {"x": _deg(pitch), "y": _deg(yaw), "z": _deg(roll)}


def get_k_uniform_cameras(
    cam_sphere: Dict[str, object],
    K: int,
    fov_deg: float = 90.0,  # Unity/AI2-THOR: vertical FOV
    aspect: float = 1.0,  # width / height
    elev_deg: float = 0.0,  # constant elevation for ALL cameras (latitude), e.g., 0 = horizontal ring
    world_origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    right_axis: Tuple[float, float, float] = (1.0, 0.0, 0.0),
    up_axis: Tuple[float, float, float] = (0.0, 1.0, 0.0),
    forward_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> List[Dict[str, Dict[str, float]]]:
    """
    Uniform distribution in azimuth only (horizontal ring).
    Returns [{"position": {...}, "rotation": {...}}, ...] length K
    """
    if K <= 0:
        return []

    center = np.array(cam_sphere["center"], dtype=np.float64).reshape(3)
    R = float(cam_sphere["radius"])
    if R <= 0:
        raise ValueError("cam_sphere radius must be > 0.")

    # --- tightest distance so sphere fits in view (both vertical & horizontal) ---
    v_half = _rad(fov_deg) * 0.5
    v_half = max(1e-6, min(math.pi / 2 - 1e-6, v_half))
    h_half = math.atan(math.tan(v_half) * float(aspect))
    half_angle = min(v_half, h_half)
    dist = R / max(1e-12, math.sin(half_angle))

    r, u, f = _basis_from_axes(right_axis, up_axis, forward_axis)

    # --- pivot direction: from center toward world origin, projected to horizontal plane ---
    origin = np.array(world_origin, dtype=np.float64).reshape(3)
    pivot = origin - center

    # project onto plane orthogonal to u (horizontal plane)
    pivot_h = pivot - u * float(np.dot(pivot, u))
    if np.linalg.norm(pivot_h) < 1e-9:
        # if origin is directly above/below center, choose a default horizontal direction
        pivot_h = f - u * float(np.dot(f, u))
    pivot_h = _normalize(pivot_h)

    # define an orthonormal basis on the horizontal plane
    perp_h = _normalize(np.cross(u, pivot_h))  # 90 deg around up

    # constant elevation for all cameras: rotate direction toward up by elev_deg
    elev = _rad(elev_deg)
    ce, se = math.cos(elev), math.sin(elev)

    cameras = []
    for i in range(K):
        theta = 2.0 * math.pi * (i / K)  # uniform azimuth
        ch, sh = math.cos(theta), math.sin(theta)

        # horizontal direction
        dir_h = pivot_h * ch + perp_h * sh  # unit
        # apply elevation (latitude): blend horizontal dir with up
        v = _normalize(dir_h * ce + u * se)

        pos = center + v * dist
        rot = lookat_rotation_aithor_stable(pos, center, world_up=u)

        cameras.append(
            {
                "position": {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])},
                "rotation": {"x": float(rot["x"]), "y": float(rot["y"]), "z": float(rot["z"])},
            }
        )

    return cameras


def get_camera_source_to_target(
    source_cam_sphere: Dict[str, object],
    target_cam_sphere: Dict[str, object],
    right_axis: Tuple[float, float, float] = (1.0, 0.0, 0.0),
    up_axis: Tuple[float, float, float] = (0.0, 1.0, 0.0),
    forward_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    surface_epsilon: float = 0.0,  # optional: push slightly OUTWARD from surface if you want
) -> Dict[str, Dict[str, float]]:
    """
    Returns a single camera dict:
      {
        "position": {"x","y","z"},
        "rotation": {"x","y","z"}
      }

    - Camera position: point on the *surface* of the source sphere closest to target center
    - Camera looks at: center of the target sphere
    - Rotation: AI2-THOR Euler (pitch=x, yaw=y, roll=z), roll-stabilized
    """

    src_c = np.array(source_cam_sphere["center"], dtype=np.float64).reshape(3)
    tgt_c = np.array(target_cam_sphere["center"], dtype=np.float64).reshape(3)

    src_r = float(source_cam_sphere["radius"])

    # Basis (mainly to get consistent world_up)
    _, u, _ = _basis_from_axes(right_axis, up_axis, forward_axis)

    # Direction from source to target
    d = tgt_c - src_c
    dist = float(np.linalg.norm(d))

    if dist < 1e-9:
        # Degenerate case: same center. Pick a deterministic direction (forward axis in world).
        dir_unit = np.array(forward_axis, dtype=np.float64)
        dir_unit = dir_unit / (np.linalg.norm(dir_unit) + 1e-12)
    else:
        dir_unit = d / dist

    # Camera on the boundary of source sphere, closest to target:
    # closest boundary point = center + dir * radius
    pos = src_c + dir_unit * (src_r + surface_epsilon)

    # Look at target center
    rot = lookat_rotation_aithor_stable(pos, tgt_c, world_up=u)

    return {
        "position": {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])},
        "rotation": {"x": float(rot["x"]), "y": float(rot["y"]), "z": float(rot["z"])},
    }


def _normalize_rgb(rgb: np.ndarray) -> np.ndarray:
    """uint8 [0,255] or float [0,1] -> float32 [0,1]."""
    if rgb.dtype == np.uint8:
        return rgb.astype(np.float32) / 255.0
    return np.clip(rgb.astype(np.float32), 0.0, 1.0)


def add_blur(rgb_f: np.ndarray, blur_level: float):
    s = max(0.0, float(blur_level))

    if s <= 0:
        return rgb_f

    import cv2

    sigma = 0.5 + s * 6.0

    out = cv2.GaussianBlur(rgb_f, (0, 0), sigmaX=sigma)
    return np.clip(out, 0.0, 1.0)


def add_ghosting(
    rgb_f: np.ndarray,
    *,
    rng: np.random.Generator,
    shift_px: int = 40,
    opacity: float = 0.5,
):
    """
    Binary ghosting:
      - if apply_ghost is False: return rgb_f unchanged
      - if True: create two randomly shifted copies (<= shift_px) and blend
    Inputs:
      rgb_f: float32 [0,1], HxWx3
      shift_px: max absolute pixel shift for dx,dy (integer)
      opacity: total ghost strength in [0,1]; higher = stronger ghost contribution
    Returns:
      rgb_ghost: float32 [0,1], HxWx3
    """

    import cv2

    H, W = rgb_f.shape[:2]
    shift_px = int(max(0, shift_px))
    if shift_px == 0:
        return rgb_f

    # clamp opacity
    a = float(np.clip(opacity, 0.0, 1.0))
    if a <= 0.0:
        return rgb_f

    def warp(img, dx, dy):
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)

    # sample two random shifts uniformly in [-shift_px, +shift_px]
    dx1 = int(rng.integers(-shift_px, shift_px + 1))
    dy1 = int(rng.integers(-shift_px, shift_px + 1))
    dx2 = int(rng.integers(-shift_px, shift_px + 1))
    dy2 = int(rng.integers(-shift_px, shift_px + 1))

    w1 = warp(rgb_f, dx1, dy1)
    w2 = warp(rgb_f, dx2, dy2)

    # keep same internal split between the two ghosts
    out = (1.0 - a) * rgb_f + (a * 0.6) * w1 + (a * 0.4) * w2
    return np.clip(out, 0.0, 1.0)


def degrade_rendered_images(
    img_list,
    *,
    blur_level: float = 0.0,
    apply_ghost: bool = False,
    seed=None,
    # ghost params
    ghost_shift_px: int = 40,
    ghost_opacity: float = 0.5,
):
    if (blur_level <= 0) and (not apply_ghost):
        return img_list

    blur_level = max(0.0, float(blur_level))

    rng = np.random.default_rng(seed)
    degraded = []

    for rgb in img_list:
        rgb_f = _normalize_rgb(rgb)

        if blur_level > 0:
            rgb_f = add_blur(rgb_f=rgb_f, blur_level=blur_level)
        if apply_ghost:
            rgb_f = add_ghosting(
                rgb_f=rgb_f,
                rng=rng,
                shift_px=ghost_shift_px,
                opacity=ghost_opacity,
            )

        degraded.append((rgb_f * 255.0 + 0.5).astype(np.uint8))

    return degraded
