import json
import numpy as np
import matplotlib.pyplot as plt

THRESHOLD_EUCLIDEAN = 0.22
THRESHOLD_HUNGARIAN = 7


def load_matches(file):
    with open(file, "r") as f:
        return json.load(f)


def compute_metrics(matches, method):

    total_matches = 0
    accepted = 0
    rejected = 0

    valid_costs = []
    all_costs = []
    shot_costs = []

    for shot in matches.values():

        shot_total = 0

        for m in shot:

            cost = m["cost"]

            total_matches += 1
            shot_total += cost
            all_costs.append(cost)

            if method == "euclidean":
                valid = cost < THRESHOLD_EUCLIDEAN
            else:
                valid = cost < THRESHOLD_HUNGARIAN

            if valid:
                accepted += 1
                valid_costs.append(cost)
            else:
                rejected += 1

        shot_costs.append(shot_total)

    avg_valid_cost = np.mean(valid_costs) if valid_costs else 0
    acceptance_rate = (accepted / total_matches) * 100

    return {
        "total_matches": total_matches,
        "accepted_matches": accepted,
        "rejected_matches": rejected,
        "acceptance_rate": acceptance_rate,
        "avg_valid_cost": avg_valid_cost,
        "shot_costs": shot_costs,
        "all_costs": all_costs
    }


def plot():

    # Load match results
    euclidean = load_matches("actor_matches_euclidean.json")
    hungarian = load_matches("actor_matches_hungarian.json")

    # Compute metrics
    e_metrics = compute_metrics(euclidean, "euclidean")
    h_metrics = compute_metrics(hungarian, "hungarian")

    print("\n===== NUMERIC RESULTS =====\n")

    print("Euclidean Greedy")
    print(e_metrics)

    print("\nHungarian Matching")
    print(h_metrics)

    # ✅ ADD THIS BLOCK HERE (for Euclidean threshold selection)
    all_costs = e_metrics["all_costs"]

    print("\n===== EUCLIDEAN COST ANALYSIS =====")
    print("Min:", min(all_costs))
    print("Max:", max(all_costs))
    print("Mean:", np.mean(all_costs))

    suggested_threshold = np.percentile(all_costs, 70)
    print("Suggested Threshold (70th percentile):", suggested_threshold)

    print("\n===== HUNGARIAN COST ANALYSIS =====")

    h_costs = h_metrics["all_costs"]

    print("Min:", min(h_costs))
    print("Max:", max(h_costs))
    print("Mean:", np.mean(h_costs))

    suggested_h_threshold = np.percentile(h_costs, 70)
    print("Suggested Hungarian Threshold:", suggested_h_threshold)

    methods = ["Euclidean", "Hungarian"]

    # Graph 1: Accepted Matches
    plt.figure()
    plt.bar(methods, [
        e_metrics["accepted_matches"],
        h_metrics["accepted_matches"]
    ])
    plt.title("Accepted Actor Matches")
    plt.ylabel("Number of Matches")
    plt.show()


    # Graph 2: Rejected Matches
    plt.figure()
    plt.bar(methods, [
        e_metrics["rejected_matches"],
        h_metrics["rejected_matches"]
    ])
    plt.title("Rejected Actor Matches")
    plt.ylabel("Number of Matches")
    plt.show()


    # Graph 3: Average Cost of Valid Matches
    plt.figure()
    plt.bar(methods, [
        e_metrics["avg_valid_cost"],
        h_metrics["avg_valid_cost"]
    ])
    plt.title("Average Cost of Valid Matches")
    plt.ylabel("Cost")
    plt.show()


    # Graph 4: Shot-wise Matching Cost
    plt.figure()
    plt.plot(e_metrics["shot_costs"], label="Euclidean")
    plt.plot(h_metrics["shot_costs"], label="Hungarian")

    plt.title("Shot-wise Matching Cost")
    plt.xlabel("Shot Index")
    plt.ylabel("Cost")
    plt.legend()
    plt.show()


    # Graph 5: Cost Distribution Histogram
    plt.figure()

    plt.hist(e_metrics["all_costs"], bins=10, alpha=0.6, label="Euclidean")
    plt.hist(h_metrics["all_costs"], bins=10, alpha=0.6, label="Hungarian")

    plt.xlim(0, 13)

    plt.title("Matching Cost Distribution")
    plt.xlabel("Matching Cost")
    plt.ylabel("Frequency")
    plt.legend()

    plt.show()


if __name__ == "__main__":
    plot()