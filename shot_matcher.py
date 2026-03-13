import json
import numpy as np
from scipy.optimize import linear_sum_assignment

MAX_MATCH_COST = 7


def weighted_distance(f1, f2):

    f1 = np.array(f1, dtype=float)
    f2 = np.array(f2, dtype=float)

    # Feature weights
    # [center_x, center_y, hip_width, torso_height, orientation, arm_extension]
    weights = np.array([2.0, 2.0, 1.0, 1.0, 0.8, 0.6])

    pose_cost = np.sqrt(np.sum(weights * (f1 - f2) ** 2))

    # spatial distance between actor centers
    spatial_dist = np.sqrt((f1[0] - f2[0])**2 + (f1[1] - f2[1])**2)

    # mild horizontal constraint
    side_penalty = abs(f1[0] - f2[0]) * 2

    # mild orientation difference penalty
    orientation_diff = abs(f1[4] - f2[4])
    orientation_penalty = orientation_diff * 1.5

    total_cost = pose_cost + spatial_dist + side_penalty + orientation_penalty

    return min(total_cost, 12)


def build_cost_matrix(actors_a, actors_b):

    rows = len(actors_a)
    cols = len(actors_b)

    size = max(rows, cols)

    cost_matrix = np.full((size, size), MAX_MATCH_COST * 2)

    for i in range(rows):
        for j in range(cols):
            cost_matrix[i][j] = weighted_distance(actors_a[i], actors_b[j])

    return cost_matrix


def match_actors():

    with open("actor_features_data.json", "r") as f:
        features = json.load(f)

    frame_names = sorted(
        features.keys(),
        key=lambda x: int(x.split("_")[1])
    )

    matches_output = {}

    for i in range(0, len(frame_names) - 1, 2):

        frame_a = frame_names[i]
        frame_b = frame_names[i + 1]

        actors_a = features[frame_a]
        actors_b = features[frame_b]

        cost_matrix = build_cost_matrix(actors_a, actors_b)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        shot_id = frame_a.split("_")[1]

        matches_output[f"shot_{shot_id}"] = []

        for r, c in zip(row_ind, col_ind):

            if r < len(actors_a) and c < len(actors_b):

                cost = float(cost_matrix[r][c])

                valid = cost < MAX_MATCH_COST

                matches_output[f"shot_{shot_id}"].append({
                    "frame_A_actor": int(r),
                    "frame_B_actor": int(c),
                    "cost": cost,
                    "valid_match": valid
                })

    with open("actor_matches_hungarian.json", "w") as f:
        json.dump(matches_output, f, indent=2)

    print("Actor matching completed!")
    print("Saved to actor_matches_hungarian.json")


if __name__ == "__main__":
    match_actors()