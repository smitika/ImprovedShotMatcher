import os
import cv2
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector

def detect_scenes_and_extract_frames(VIDEO_PATH, OUTPUT_DIR):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    video = open_video(VIDEO_PATH)

    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=30.0))
    scene_manager.detect_scenes(video)

    scene_list = scene_manager.get_scene_list()

    print(f"Total scenes detected: {len(scene_list)}")

    cap = cv2.VideoCapture(VIDEO_PATH)

    for i, scene in enumerate(scene_list):

        end_frame = scene[1].get_frames()
        cap.set(cv2.CAP_PROP_POS_FRAMES, end_frame - 1)
        ret, frame = cap.read()

        if ret:
            cv2.imwrite(f"{OUTPUT_DIR}/shot_{i+1}_last.jpg", frame)

        if i < len(scene_list) - 1:

            next_start = scene_list[i+1][0].get_frames()
            cap.set(cv2.CAP_PROP_POS_FRAMES, next_start)
            ret, frame = cap.read()

            if ret:
                cv2.imwrite(f"{OUTPUT_DIR}/shot_{i+1}_next_first.jpg", frame)

    cap.release()

    print("Frame extraction completed")