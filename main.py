import os
import shutil

from scene_detector import detect_scenes_and_extract_frames
from pose_extractor import extract_pose
from feature_extractor import generate_features
from euclidean_matcher import match_actors_euclidean
from shot_matcher import match_actors
from visualize_matches import draw_matches_window
from evaluate_matchers import plot

VIDEO_PATH = "input_video2.mp4"
OUTPUT_DIR = "output_frames"


# CLEAN PREVIOUS DATA
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

os.makedirs(OUTPUT_DIR)

files_to_remove = [
    "pose_data.json",
    "actor_features_data.json",
    "actor_matches_euclidean.json",
    "actor_matches_hungarian.json"
]

for f in files_to_remove:
    if os.path.exists(f):
        os.remove(f)

print("Previous run data cleared")


# SCENE DETECTION + FRAME EXTRACTION
detect_scenes_and_extract_frames(VIDEO_PATH, OUTPUT_DIR)

# MEDIAPIPE POSE
extract_pose(OUTPUT_DIR)

# FEATURE EXTRACTION
generate_features()

# EUCLIDEAN MATCHING
match_actors_euclidean()

# HUNGARIAN MATCHING
match_actors()

# VISUALIZATION
draw_matches_window()

#plot
plot()