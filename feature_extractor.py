import json
import math

VISIBILITY_THRESHOLD = 0.5


def distance(p1, p2):
    return math.sqrt((p1["x"] - p2["x"])**2 + (p1["y"] - p2["y"])**2)


def is_visible(p):
    return p["visibility"] >= VISIBILITY_THRESHOLD


def extract_actor_features(landmarks):

    # Important body landmarks
    left_shoulder = landmarks[11]
    right_shoulder = landmarks[12]
    left_hip = landmarks[23]
    right_hip = landmarks[24]
    left_elbow = landmarks[13]
    right_elbow = landmarks[14]

    # Skip actor if shoulders not visible
    if not (is_visible(left_shoulder) and is_visible(right_shoulder)):
        return None

    # Actor center
    center_x = (left_shoulder["x"] + right_shoulder["x"]) / 2
    center_y = (left_shoulder["y"] + right_shoulder["y"]) / 2

    # Shoulder width (used for normalization)
    shoulder_width = distance(left_shoulder, right_shoulder)

    if shoulder_width == 0:
        return None

    # Hip width
    hip_width = distance(left_hip, right_hip)

    # Torso height
    hip_center_y = (left_hip["y"] + right_hip["y"]) / 2
    torso_height = abs(center_y - hip_center_y)

    # Normalize measurements
    normalized_hip_width = hip_width / shoulder_width
    normalized_torso_height = torso_height / shoulder_width

    # Body orientation
    orientation = math.atan2(
        right_shoulder["y"] - left_shoulder["y"],
        right_shoulder["x"] - left_shoulder["x"]
    )

    # Robust Arm extension calculation
    left_arm = 0
    right_arm = 0

    if is_visible(left_elbow):
        left_arm = distance(left_shoulder, left_elbow)

    if is_visible(right_elbow):
        right_arm = distance(right_shoulder, right_elbow)

    arm_extension = (left_arm + right_arm) / 2 / shoulder_width

    # Final feature vector (always 6 values)
    features = [
        center_x,
        center_y,
        normalized_hip_width,
        normalized_torso_height,
        orientation,
        arm_extension
    ]

    return features


def generate_features():

    with open("pose_data.json", "r") as f:
        pose_data = json.load(f)

    actor_features = {}

    for frame_name, actors in pose_data.items():

        actor_features[frame_name] = []

        for actor_landmarks in actors:

            if len(actor_landmarks) < 25:
                continue

            features = extract_actor_features(actor_landmarks)

            if features is not None:
                actor_features[frame_name].append(features)

    with open("actor_features_data.json", "w") as f:
        json.dump(actor_features, f, indent=2)

    print("Feature extraction completed!")
    print("Saved to actor_features_data.json")
