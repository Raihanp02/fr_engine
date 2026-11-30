import numpy as np
import cv2
from dataclasses import dataclass
import math

@dataclass(frozen=True, slots=True)
class PosePolicy:
    max_roll_deg: float
    max_yaw: float        # |nose_x - eye_mid_x| / eye_dist
    pitch_range: tuple[float, float]   # (nose_y-eye_y)/(mouth_y-nose_y)

@dataclass(frozen=True, slots=True)
class AlignPolicy:
    max_err: float
    max_roll_deg: float
    min_eye_px: float
    pose: PosePolicy | None = None       # None = skip the pose check

@dataclass(frozen=True, slots=True)
class AlignResult:
    image: np.ndarray | None
    ok: bool
    reason: str | None = None
    err: float = 0.0          # landmark residual / eye distance (lower is better)
    roll_deg: float = 0.0
    eye_px: float = 0.0       # eye distance in the SOURCE image

ARC_TEMPLATE = np.array([
    [38.2946, 51.6963],   # left eye
    [73.5318, 51.5014],   # right eye
    [56.0252, 71.7366],   # nose tip
    [41.5493, 92.3655],   # left mouth corner
    [70.7299, 92.2041],   # right mouth corner
], dtype=np.float32)

ENROLL_POSE = PosePolicy(max_roll_deg=15, max_yaw=0.15, pitch_range=(0.6, 1.6))
LIVE_POSE   = PosePolicy(max_roll_deg=35, max_yaw=0.35, pitch_range=(0.4, 2.5))

ENROLL_POLICY = AlignPolicy(max_err=0.06, max_roll_deg=20, min_eye_px=40, pose=ENROLL_POSE)
LIVE_POLICY   = AlignPolicy(max_err=0.15, max_roll_deg=45, min_eye_px=20, pose=LIVE_POSE)

TEMPLATE_EYE_DIST = float(np.linalg.norm(ARC_TEMPLATE[0] - ARC_TEMPLATE[1]))

def check_pose(lmk: np.ndarray, policy: PosePolicy) -> str | None:
    """Returns None if OK, else a reason string. lmk: (5, 2) float."""
    le, re, nose, lm, rm = lmk
    eye_vec = re - le
    eye_dist = float(np.hypot(*eye_vec))
    if eye_dist < 1e-6:
        return "degenerate_eyes"

    roll = np.degrees(np.arctan2(eye_vec[1], eye_vec[0]))
    if abs(roll) > policy.max_roll_deg:
        return "too_tilted"

    eye_mid = (le + re) / 2
    yaw = abs(nose[0] - eye_mid[0]) / eye_dist
    if yaw > policy.max_yaw:
        return "too_turned"

    mouth_mid = (lm + rm) / 2
    denom = mouth_mid[1] - nose[1]
    if denom <= 1e-6:
        return "bad_geometry"
    pitch = (nose[1] - eye_mid[1]) / denom
    lo, hi = policy.pitch_range
    if not lo <= pitch <= hi:
        return "bad_pitch"
    return None

def to_5pts(landmarks) -> np.ndarray | None:
    lm = np.asarray(landmarks, dtype=np.float32)
    if lm.shape == (106, 2):
        return lm[[38, 88, 86, 52, 61]]
    if lm.shape == (5, 2):
        return lm
    return None     

def align_face(image, landmarks, policy: AlignPolicy) -> AlignResult:
    kps = to_5pts(landmarks)
    if kps is None or not np.isfinite(kps).all():
        return AlignResult(None, False, "bad_landmarks")

    M, _ = cv2.estimateAffinePartial2D(kps, ARC_TEMPLATE, method=cv2.LMEDS)
    if M is None:
        return AlignResult(None, False, "transform_failed")

    scale = math.hypot(M[0, 0], M[1, 0])
    if scale < 1e-6:
        return AlignResult(None, False, "degenerate_transform")
    roll = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    eye_px = TEMPLATE_EYE_DIST / scale

    mapped = kps @ M[:, :2].T + M[:, 2]
    err = float(np.linalg.norm(mapped - ARC_TEMPLATE, axis=1).mean() / TEMPLATE_EYE_DIST)

    reason = None
    if err > policy.max_err:
        reason = "landmarks_inconsistent"
    elif eye_px < policy.min_eye_px:
        reason = "face_too_small"
    elif policy.pose is not None:
        reason = check_pose(kps, policy.pose)        # roll, yaw, pitch

    if reason is not None:
        return AlignResult(None, False, reason, err, roll, eye_px)

    aligned = cv2.warpAffine(image, M, (112, 112), borderValue=0)
    return AlignResult(aligned, True, None, err, roll, eye_px)

def convert_landmark(self, landmarks, bbox):
    x1, y1, x2, y2 = bbox
    
    new_landmarks = landmarks.copy()   # <- important
    new_landmarks[:, 0] -= x1
    new_landmarks[:, 1] -= y1
    
    return new_landmarks