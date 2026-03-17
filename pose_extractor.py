import os
import cv2
import json
import mediapipe as mp

def extract_pose(OUTPUT_DIR):

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="pose_landmarker_lite.task"),
        running_mode=VisionRunningMode.IMAGE,
        num_poses=4
    )

    pose_landmarker = PoseLandmarker.create_from_options(options)

    pose_data = {}

    for filename in os.listdir(OUTPUT_DIR):

        if not filename.endswith(".jpg"):
            continue

        path = os.path.join(OUTPUT_DIR, filename)

        img = cv2.imread(path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=img_rgb
        )

        result = pose_landmarker.detect(mp_image)

        pose_data[filename] = []

        if result.pose_landmarks:

            for person in result.pose_landmarks:

                keypoints = []

                for lm in person:
                    keypoints.append({
                        "x": lm.x,
                        "y": lm.y,
                        "z": lm.z,
                        "visibility": lm.visibility
                    })

                pose_data[filename].append(keypoints)

    with open("pose_data.json", "w") as f:
        json.dump(pose_data, f, indent=2)

    print("Pose extraction complete")