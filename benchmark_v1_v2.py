
import random
import time
import string
import statistics

import short_text_solver as solver


ALPHABET = string.ascii_uppercase

SOURCE_TEXT = """
THE HISTORY OF SCIENCE IS A STORY OF PEOPLE TRYING TO UNDERSTAND
THE WORLD AROUND THEM. THEY OBSERVED THE STARS, STUDIED THE EARTH,
BUILT MACHINES, DEVELOPED MATHEMATICS AND DISCOVERED NEW IDEAS.
KNOWLEDGE GROWS WHEN PEOPLE ASK QUESTIONS AND TEST THEIR ANSWERS.
THE PROCESS IS NEVER FINISHED BECAUSE EVERY DISCOVERY CAN LEAD
TO ANOTHER QUESTION AND ANOTHER EXPERIMENT.

COMPUTERS HAVE CHANGED THE WAY PEOPLE WORK AND COMMUNICATE.
PROGRAMMING ALLOWS US TO CREATE TOOLS THAT SOLVE COMPLEX PROBLEMS.
EVERY ALGORITHM FOLLOWS A SERIES OF INSTRUCTIONS AND OPERATIONS.
SOME PROBLEMS REQUIRE LOGIC WHILE OTHERS REQUIRE CREATIVITY.
THE BEST RESULTS OFTEN COME FROM TESTING DIFFERENT APPROACHES.

HISTORY IS FULL OF UNSOLVED QUESTIONS AND MYSTERIES.
RESEARCHERS COLLECT EVIDENCE AND SEARCH FOR CONNECTIONS.
A GOOD THEORY MUST EXPLAIN THE AVAILABLE FACTS AND SURVIVE TESTING.
NEW INFORMATION CAN CHANGE WHAT WE BELIEVE ABOUT THE PAST.
CAREFUL ANALYSIS IS IMPORTANT WHEN THE EVIDENCE IS UNCERTAIN.
"""

LENGTHS = [10, 15, 20, 25, 30]

TRIALS_PER_LENGTH = 10
RESTARTS = 10
ITERATIONS = 5000

BASE_SEED = 20261129


def normalize(text):
    return "".join(
        char
        for char in text.upper()
        if char in ALPHABET
    )


def make_cipher(plaintext, seed):
    rng = random.Random(seed)

    shuffled = list(ALPHABET)
    rng.shuffle(shuffled)

    encryption = dict(zip(ALPHABET, shuffled))

    return "".join(
        encryption.get(char, char)
        for char in plaintext.upper()
    )


def accuracy(original, decoded):
    original = normalize(original)
    decoded = normalize(decoded)

    if not original:
        return 0.0

    if len(original) != len(decoded):
        return 0.0

    correct = sum(
        first == second
        for first, second in zip(original, decoded)
    )

    return correct / len(original) * 100


def make_initial_keys(seed):
    rng = random.Random(seed)

    keys = []

    for _ in range(RESTARTS):
        shuffled = list(ALPHABET)
        rng.shuffle(shuffled)

        keys.append("".join(shuffled))

    return keys


def run_solver(
    ciphertext,
    original,
    initial_keys,
    seed,
    use_overall_score
):
    accuracies = []

    start = time.perf_counter()

    for index, initial_key in enumerate(initial_keys):

        random.seed(seed + index)

        result = solver.search_candidate(
            ciphertext,
            initial_key,
            iterations=ITERATIONS,
            use_overall_score=use_overall_score
        )

        current_accuracy = accuracy(
            original,
            result["plaintext"]
        )

        accuracies.append(current_accuracy)

    elapsed = time.perf_counter() - start

    return {
        "best": max(accuracies),
        "average": statistics.mean(accuracies),
        "time": elapsed,
        "accuracies": accuracies
    }


def print_trial(
    trial,
    old_result,
    new_result
):
    if old_result["best"] > new_result["best"]:
        winner = "OLD"
    elif new_result["best"] > old_result["best"]:
        winner = "NEW"
    else:
        winner = "DRAW"

    print(
        f"Trial {trial:02d} | "
        f"OLD: {old_result['best']:6.2f}% "
        f"({old_result['time']:.2f}s) | "
        f"NEW: {new_result['best']:6.2f}% "
        f"({new_result['time']:.2f}s) | "
        f"{winner}"
    )


def print_summary(name, results):
    best_scores = [
        result["best"]
        for _, result in results
    ]

    average_scores = [
        result["average"]
        for _, result in results
    ]

    times = [
        result["time"]
        for _, result in results
    ]

    print(f"\n{name}")

    print(
        "Average best accuracy:",
        f"{statistics.mean(best_scores):.2f}%"
    )

    print(
        "Median best accuracy:",
        f"{statistics.median(best_scores):.2f}%"
    )

    print(
        "Average restart accuracy:",
        f"{statistics.mean(average_scores):.2f}%"
    )

    print(
        "Total time:",
        f"{sum(times):.2f}s"
    )

    print(
        "Average time per trial:",
        f"{statistics.mean(times):.2f}s"
    )


def main():
    clean_source = normalize(SOURCE_TEXT)

    all_results = {
        "OLD": [],
        "NEW": []
    }

    old_wins = 0
    new_wins = 0
    draws = 0

    print("=" * 72)
    print("CICADA RESEARCH ENGINE — OLD vs NEW")
    print("=" * 72)

    print(f"Trials per length: {TRIALS_PER_LENGTH}")
    print(f"Restarts per trial: {RESTARTS}")
    print(f"Iterations per restart: {ITERATIONS}")

    print()
    print("OLD = language model + exact dictionary")
    print("NEW = language model + exact + approximate dictionary")
    print()

    for length in LENGTHS:

        print("\n" + "=" * 72)
        print(f"TEXT LENGTH: {length}")
        print("=" * 72)

        for trial in range(TRIALS_PER_LENGTH):

            seed = (
                BASE_SEED
                + length * 100
                + trial
            )

            start_position = (
                trial * 13
            ) % (len(clean_source) - length + 1)

            original = clean_source[
                start_position:
                start_position + length
            ]

            ciphertext = make_cipher(
                original,
                seed
            )

            initial_keys = make_initial_keys(
                seed + 50000
            )

            solver_seed = seed + 100000

            old_result = run_solver(
                ciphertext,
                original,
                initial_keys,
                solver_seed,
                use_overall_score=False
            )

            new_result = run_solver(
                ciphertext,
                original,
                initial_keys,
                solver_seed,
                use_overall_score=True
            )

            all_results["OLD"].append(
                (length, old_result)
            )

            all_results["NEW"].append(
                (length, new_result)
            )

            print_trial(
                trial + 1,
                old_result,
                new_result
            )

            if old_result["best"] > new_result["best"]:
                old_wins += 1

            elif new_result["best"] > old_result["best"]:
                new_wins += 1

            else:
                draws += 1

    print("\n" + "=" * 72)
    print("FINAL SCOREBOARD")
    print("=" * 72)

    print_summary(
        "OLD",
        all_results["OLD"]
    )

    print_summary(
        "NEW",
        all_results["NEW"]
    )

    print("\n" + "=" * 72)
    print("HEAD-TO-HEAD")
    print("=" * 72)

    print("OLD wins:", old_wins)
    print("NEW wins:", new_wins)
    print("Draws:", draws)

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
