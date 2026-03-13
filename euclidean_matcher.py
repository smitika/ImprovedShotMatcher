import json
import numpy as np

MAX_MATCH_COST = 7


def euclidean_distance(f1, f2):

    f1 = np.array(f1, dtype=float)
    f2 = np.array(f2, dtype=float)

    return np.linalg.norm(f1 - f2)


def match_actors_euclidean():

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

        shot_id = frame_a.split("_")[1]

        matches_output[f"shot_{shot_id}"] = []

        used_b = set()

        for a_idx, actor_a in enumerate(actors_a):

            best_cost = float("inf")
            best_match = None

            for b_idx, actor_b in enumerate(actors_b):

                if b_idx in used_b:
                    continue

                cost = euclidean_distance(actor_a, actor_b)

                if cost < best_cost:
                    best_cost = cost
                    best_match = b_idx

            if best_match is not None:
                used_b.add(best_match)

                matches_output[f"shot_{shot_id}"].append({
                    "frame_A_actor": int(a_idx),
                    "frame_B_actor": int(best_match),
                    "cost": float(best_cost),
                    "valid_match": bool(best_cost < MAX_MATCH_COST)
                })

    with open("actor_matches_euclidean.json", "w") as f:
        json.dump(matches_output, f, indent=2)

    print("Euclidean baseline matching completed")
    print("Saved to actor_matches_euclidean.json")


if __name__ == "__main__":
    match_actors_euclidean()