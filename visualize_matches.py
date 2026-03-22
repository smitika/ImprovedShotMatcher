import cv2
import json

FRAMES_FOLDER = "output_frames/"

DISPLAY_WIDTH = 700
DISPLAY_HEIGHT = 400

THRESHOLD_EUCLIDEAN = 0.22
THRESHOLD_HUNGARIAN = 7


def resize_frame(img):
    return cv2.resize(img, (DISPLAY_WIDTH, DISPLAY_HEIGHT))


def get_color_and_label(cost, method):

    if method == "euclidean":

        if cost <= 0.10:
            return (0, 255, 0), "STRONG"      # Green
        elif cost <= 0.18:
            return (0, 255, 255), "MODERATE"  # Yellow
        elif cost <= THRESHOLD_EUCLIDEAN:
            return (0, 165, 255), "WEAK"      # Orange
        else:
            return (0, 0, 255), "STRONG"      # Red

    else:  # Hungarian

        if cost <= 2:
            return (0, 255, 0), "STRONG"
        elif cost <= 5:
            return (0, 255, 255), "MODERATE"
        elif cost <= THRESHOLD_HUNGARIAN:
            return (0, 165, 255), "WEAK"
        else:
            return (0, 0, 255), "STRONG"


def draw_matches(canvas, match_list, actorsA, actorsB, method):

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

        # Get color + strength label
        color, strength = get_color_and_label(cost, method)

        # Validity based on threshold
        if method == "euclidean":
            valid = cost < THRESHOLD_EUCLIDEAN
        else:
            valid = cost < THRESHOLD_HUNGARIAN

        label = "VALID" if valid else "REJECT"

        # Draw points
        cv2.circle(canvas, (x1, y1), 6, color, -1)
        cv2.circle(canvas, (x2, y2), 6, color, -1)

        # Draw line
        cv2.line(canvas, (x1, y1), (x2, y2), color, 2)

        # Show cost + strength + validity
        cv2.putText(canvas,
                    f"{cost:.2f} ({strength}, {label})",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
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
            "euclidean"
        )

        canvas_hung = draw_matches(
            canvas_hung,
            hungarian[shot],
            actorsA,
            actorsB,
            "hungarian"
        )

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

        # Updated Legend
        cv2.putText(comparison,
                    "Green: Strong | Yellow: Moderate | Orange: Weak | Red: Reject",
                    (20, DISPLAY_HEIGHT * 2 - 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2)

        cv2.putText(comparison,
                    "Label shows: (Strength, VALID/REJECT)",
                    (20, DISPLAY_HEIGHT * 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2)

        cv2.namedWindow("ShotMatcher Comparison", cv2.WINDOW_NORMAL)
        cv2.imshow("ShotMatcher Comparison", comparison)

        cv2.waitKey(0)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    draw_matches_window()