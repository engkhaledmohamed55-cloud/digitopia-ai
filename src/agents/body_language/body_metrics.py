import math
import numpy as np
from collections import defaultdict

# -----------------------------
# Helpers
# -----------------------------

KP_CONF_TH = 0.4
SMOOTH_ALPHA = 0.3


def safe_float(x, default=0.0):
    try:
        if x is None or isinstance(x, bool):
            return default
        x = float(x)
        if math.isnan(x) or math.isinf(x):
            return default
        return x
    except Exception:
        return default


def smooth_point(prev, curr, alpha=SMOOTH_ALPHA):
    if prev is None:
        return curr
    return alpha * curr + (1 - alpha) * prev


# -----------------------------
# Core Metrics
# -----------------------------

def compute_body_language_metrics(yolo_results):
    """
    Input:
        yolo_results: generator from YOLO PoseExtractor

    Output:
        {
            "per_person": {
                track_id: {
                    "gesture_rate": float,
                    "posture_stability": float,
                    "head_movement": float
                }
            },
            "team_summary": {...}
        }
    """

    gesture_frames = defaultdict(int)
    total_frames = defaultdict(int)
    posture_values = defaultdict(list)
    nose_positions = defaultdict(list)
    last_nose = {}

    # -----------------------------
    # Frame processing
    # -----------------------------
    for r in yolo_results:
        if r.keypoints is None or r.boxes is None or r.boxes.id is None:
            continue

        track_ids = r.boxes.id.cpu().numpy()
        keypoints = r.keypoints.xy.cpu().numpy()
        kp_conf = r.keypoints.conf.cpu().numpy()

        for i, pid in enumerate(track_ids):
            kpts = keypoints[i]
            conf = kp_conf[i]

            total_frames[int(pid)] += 1

            # -------------------------
            # Gesture detection
            # -------------------------
            left_valid = conf[7] > KP_CONF_TH and conf[9] > KP_CONF_TH
            right_valid = conf[8] > KP_CONF_TH and conf[10] > KP_CONF_TH

            if (
                (left_valid and kpts[9][1] < kpts[7][1]) or
                (right_valid and kpts[10][1] < kpts[8][1])
            ):
                gesture_frames[int(pid)] += 1

            # -------------------------
            # Posture stability
            # -------------------------
            if (
                conf[5] > KP_CONF_TH and conf[6] > KP_CONF_TH and
                conf[11] > KP_CONF_TH and conf[12] > KP_CONF_TH
            ):
                shoulder_y = (kpts[5][1] + kpts[6][1]) / 2
                hip_y = (kpts[11][1] + kpts[12][1]) / 2
                posture_values[int(pid)].append(hip_y - shoulder_y)

            # -------------------------
            # Head movement (smoothed)
            # -------------------------
            if conf[0] > KP_CONF_TH:
                raw_nose = kpts[0]
                smooth_nose = smooth_point(last_nose.get(int(pid)), raw_nose)
                last_nose[int(pid)] = smooth_nose
                nose_positions[int(pid)].append(smooth_nose)

    # -----------------------------
    # Per-person metrics
    # -----------------------------
    per_person = {}

    for pid in total_frames:
        per_person[pid] = {
            "gesture_rate": safe_float(
                gesture_frames[pid] / max(total_frames[pid], 1)
            ),
            "posture_stability": safe_float(
                np.std(posture_values[pid]) if posture_values[pid] else 0.0
            ),
            "head_movement": safe_float(
                np.std(nose_positions[pid], axis=0).mean()
                if len(nose_positions[pid]) > 1 else 0.0
            )
        }

    # -----------------------------
    # Team summary
    # -----------------------------
    if per_person:
        team_summary = {
            "team_gesture_rate": safe_float(
                np.mean([m["gesture_rate"] for m in per_person.values()])
            ),
            "team_posture_stability": safe_float(
                np.mean([m["posture_stability"] for m in per_person.values()])
            ),
            "team_head_movement": safe_float(
                np.mean([m["head_movement"] for m in per_person.values()])
            ),
            "participation_balance": safe_float(
                np.std([m["gesture_rate"] for m in per_person.values()])
            )
        }
    else:
        team_summary = {}

    return {
        "per_person": per_person,
        "team_summary": team_summary
    }
