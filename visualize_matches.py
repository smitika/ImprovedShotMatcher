
import cv2
import json

FRAMES_FOLDER = "output_frames/"

DISPLAY_WIDTH = 700
DISPLAY_HEIGHT = 400


def resize_frame(img):
    return cv2.resize(img, (DISPLAY_WIDTH, DISPLAY_HEIGHT))


def draw_matches(canvas, match_list, actorsA, actorsB, w1, h1, w2, h2):

    for m in match_list:

        a = m["frame_A_actor"]
        b = m["frame_B_actor"]

        if a >= len(actorsA) or b >= len(actorsB):
            continue

        x1 = int(actorsA[a][0] * DISPLAY_WIDTH)
        y1 = int(actorsA[a][1] * DISPLAY_HEIGHT)

        x2 = int(actorsB[b][0] * DISPLAY_WIDTH) + DISPLAY_WIDTH
        y2 = int(actorsB[b][1] * DISPLAY_HEIGHT)

        cost = m["cost"]

        if cost < 2:
            color = (0, 255, 0)
        elif cost < 5:
            color = (0, 255, 255)
        elif cost < 7:
            color = (0, 165, 255)
        else:
            color = (0, 0, 255)

        cv2.circle(canvas, (x1, y1), 6, color, -1)
        cv2.circle(canvas, (x2, y2), 6, color, -1)

        cv2.line(canvas, (x1, y1), (x2, y2), color, 2)

        cv2.putText(canvas,
                    f"{cost:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2)

    return canvas


def draw_matches_window():

    with open("actor_features_data.json") as f:
        features = json.load(f)

    with open("actor_matches_hungarian.json") as f:
        hungarian = json.load(f)

    with open("actor_matches_euclidean.json") as f:
        euclidean = json.load(f)

    for shot in hungarian.keys():

        shot_id = shot.split("_")[1]

        frameA = f"shot_{shot_id}_last.jpg"
        frameB = f"shot_{shot_id}_next_first.jpg"

        imgA = cv2.imread(FRAMES_FOLDER + frameA)
        imgB = cv2.imread(FRAMES_FOLDER + frameB)

        if imgA is None or imgB is None:
            continue

        imgA = resize_frame(imgA)
        imgB = resize_frame(imgB)

        actorsA = features[frameA]
        actorsB = features[frameB]

        canvas_euclid = cv2.hconcat([imgA.copy(), imgB.copy()])
        canvas_hung = cv2.hconcat([imgA.copy(), imgB.copy()])

        canvas_euclid = draw_matches(
            canvas_euclid,
            euclidean[shot],
            actorsA,
            actorsB,
            DISPLAY_WIDTH,
            DISPLAY_HEIGHT,
            DISPLAY_WIDTH,
            DISPLAY_HEIGHT
        )

        canvas_hung = draw_matches(
            canvas_hung,
            hungarian[shot],
            actorsA,
            actorsB,
            DISPLAY_WIDTH,
            DISPLAY_HEIGHT,
            DISPLAY_WIDTH,
            DISPLAY_HEIGHT
        )

        # Add labels
        cv2.putText(canvas_euclid,
                    "EUCLIDEAN BASELINE",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2)

        cv2.putText(canvas_hung,
                    "HUNGARIAN MATCHING (IMPROVED)",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2)

        comparison = cv2.vconcat([canvas_euclid, canvas_hung])

        cv2.line(comparison,
                 (0, DISPLAY_HEIGHT),
                 (DISPLAY_WIDTH * 2, DISPLAY_HEIGHT),
                 (255, 255, 255),
                 2)

        cv2.namedWindow("ShotMatcher Comparison", cv2.WINDOW_NORMAL)
        cv2.imshow("ShotMatcher Comparison", comparison)

        cv2.waitKey(0)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    draw_matches_window()