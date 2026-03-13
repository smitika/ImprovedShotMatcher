import os
import cv2
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
import json
import mediapipe as mp
from feature_extractor import generate_features
from shot_matcher import match_actors
from visualize_matches import draw_matches_window
from euclidean_matcher import match_actors_euclidean

VIDEO_PATH = "input_video.mp4"
OUTPUT_DIR = "output_frames"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Scene detection
video = open_video(VIDEO_PATH)
scene_manager = SceneManager()
scene_manager.add_detector(ContentDetector(threshold=30.0))
scene_manager.detect_scenes(video)
scene_list = scene_manager.get_scene_list()
print(f"Total scenes detected: {len(scene_list)}")

# Extract boundary frames
cap = cv2.VideoCapture(VIDEO_PATH)
for i, scene in enumerate(scene_list):
    end_frame = scene[1].get_frames()
    cap.set(cv2.CAP_PROP_POS_FRAMES, end_frame - 1)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(f"{OUTPUT_DIR}/shot_{i + 1}_last.jpg", frame)

    if i < len(scene_list) - 1:
        next_start_frame = scene_list[i + 1][0].get_frames()
        cap.set(cv2.CAP_PROP_POS_FRAMES, next_start_frame)
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(f"{OUTPUT_DIR}/shot_{i + 1}_next_first.jpg", frame)

cap.release()
print("Frame extraction completed.")

#mediapipe pose
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='pose_landmarker_lite.task'),
    running_mode=VisionRunningMode.IMAGE,
    num_poses=4
)
pose_landmarker = PoseLandmarker.create_from_options(options)
print("PoseLandmarker model loaded successfully!")

pose_data={}

for filename in os.listdir(OUTPUT_DIR):
    if not filename.lower().endswith(".jpg"):
        continue

    img_path = os.path.join(OUTPUT_DIR, filename)
    image = cv2.imread(img_path)
    if image is None:
        continue
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=image_rgb
    )

    result = pose_landmarker.detect(mp_image)
    pose_data[filename] = []
    if result.pose_landmarks:
        for person_landmarks in result.pose_landmarks:
            keypoints = []
            for lm in person_landmarks:
                keypoints.append({
                    "x": lm.x,
                    "y": lm.y,
                    "z": lm.z,
                    "visibility": lm.visibility
                })
            pose_data[filename].append(keypoints)
    else:
        pose_data[filename] = []
with open("pose_data.json", "w") as f:
    json.dump(pose_data, f, indent=2)
print("Pose keypoints extraction completed! Data saved to pose_data.json")

generate_features()

match_actors()
match_actors_euclidean()

print("Visualizing matches...")
draw_matches_window()