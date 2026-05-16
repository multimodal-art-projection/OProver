import argparse
import glob
import json
import os
import re
from collections import defaultdict


FILE_PATTERN = re.compile(r"part_(\d+)_round(\d+)_proof\.jsonl$")


def calculate_unbiased_pass_at_k(n, c, k):
    if n < k:
        return None

    if c == n:
        return 1.0

    if c == 0:
        return 0.0

    prob_all_fail = 1.0
    for i in range(k):
        prob_all_fail *= (n - c - i) / (n - i)
    return 1.0 - prob_all_fail


def parse_k_list(k_list_str):
    values = []
    for token in k_list_str.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid k: {token}") from exc
        if value <= 0:
            raise argparse.ArgumentTypeError(f"k must be a positive integer: {token}")
        values.append(value)

    if not values:
        raise argparse.ArgumentTypeError("at least one k value must be provided")

    return sorted(set(values))


def parse_part_round(file_path):
    match = FILE_PATTERN.search(os.path.basename(file_path))
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def is_success_with_sorry(data):
    if data.get("success", False):
        return True

    has_sorry = data.get("has_sorry", False)
    error_messages = data.get("error_messages", "").strip()

    if not has_sorry:
        return False

    if not error_messages:
        return True

    for line in error_messages.split("\n"):
        line_lower = line.lower().strip()
        if not line_lower:
            continue
        if "sorry" in line_lower:
            continue
        if (
            "lean errors:" in line_lower
            or "server error:" in line_lower
            or "client error:" in line_lower
        ):
            return False

    return True


def collect_problem_stats(files):
    all_parts = set()
    all_rounds = set()
    problem_stats_original = defaultdict(lambda: defaultdict(dict))
    problem_stats_with_sorry = defaultdict(lambda: defaultdict(dict))

    observed_total_records = 0
    observed_original_success_count = 0
    observed_with_sorry_success_count = 0
    observed_only_sorry_count = 0

    for file_path in files:
        parsed = parse_part_round(file_path)
        if parsed is None:
            print(f"Skipping file with unparseable part/round: {file_path}")
            continue

        part_idx, round_idx = parsed
        all_parts.add(part_idx)
        all_rounds.add(round_idx)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    code_key = data.get("lean_code", "").strip()
                    if not code_key:
                        continue

                    original_success = data.get("success", False)
                    success_with_sorry = is_success_with_sorry(data)

                    problem_stats_original[code_key][part_idx][round_idx] = original_success
                    problem_stats_with_sorry[code_key][part_idx][round_idx] = success_with_sorry

                    observed_total_records += 1
                    if original_success:
                        observed_original_success_count += 1
                    if success_with_sorry:
                        observed_with_sorry_success_count += 1
                    if success_with_sorry and not original_success:
                        observed_only_sorry_count += 1
        except Exception as exc:
            print(f"Error reading {file_path}: {exc}")

    return {
        "all_parts": sorted(all_parts),
        "all_rounds": sorted(all_rounds),
        "problem_stats_original": problem_stats_original,
        "problem_stats_with_sorry": problem_stats_with_sorry,
        "observed_total_records": observed_total_records,
        "observed_original_success_count": observed_original_success_count,
        "observed_with_sorry_success_count": observed_with_sorry_success_count,
        "observed_only_sorry_count": observed_only_sorry_count,
    }


def aggregate_part_outcomes(problem_stats, all_parts):
    """Each part counts as one sample. If any round succeeds for a part, that part is marked successful."""
    aggregated = {}
    for code_key, part_map in problem_stats.items():
        outcomes = []
        for part in all_parts:
            round_map = part_map.get(part, {})
            if not round_map:
                continue
            outcomes.append(any(round_map.values()))
        aggregated[code_key] = outcomes
    return aggregated


def summarize_effective_counts(evaluation_original, evaluation_with_sorry):
    effective_sample_counts = [len(outcomes) for outcomes in evaluation_original.values()]
    effective_total_samples = sum(effective_sample_counts)
    effective_original_success_count = sum(
        sum(1 for value in outcomes if value) for outcomes in evaluation_original.values()
    )
    effective_with_sorry_success_count = sum(
        sum(1 for value in outcomes if value) for outcomes in evaluation_with_sorry.values()
    )

    return {
        "avg_effective_n": sum(effective_sample_counts) / len(effective_sample_counts),
        "min_effective_n": min(effective_sample_counts),
        "max_effective_n": max(effective_sample_counts),
        "effective_total_samples": effective_total_samples,
        "effective_original_success_count": effective_original_success_count,
        "effective_with_sorry_success_count": effective_with_sorry_success_count,
        "effective_only_sorry_count": (
            effective_with_sorry_success_count - effective_original_success_count
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Calculate unbiased Pass@k with part-level samples."
    )
    parser.add_argument("directory", type=str, help='Directory containing *proof.jsonl files')
    parser.add_argument(
        "--k-list",
        type=parse_k_list,
        default=parse_k_list("1,2,4,8,16,32,64,128,192"),
        help='Comma-separated k list, e.g. "1,8,32,192"',
    )
    args = parser.parse_args()

    pattern = os.path.join(args.directory, "**", "*proof.jsonl")
    files = glob.glob(pattern, recursive=True)
    if not files:
        print(f"❌ No *proof.jsonl files found in directory '{args.directory}'.")
        return

    print(f"📂 Processing {len(files)} files...")

    stats = collect_problem_stats(files)
    total_problems = len(stats["problem_stats_original"])
    if total_problems == 0:
        print("❌ No valid data extracted.")
        return

    evaluation_original = aggregate_part_outcomes(
        stats["problem_stats_original"], stats["all_parts"]
    )
    evaluation_with_sorry = aggregate_part_outcomes(
        stats["problem_stats_with_sorry"], stats["all_parts"]
    )
    effective = summarize_effective_counts(evaluation_original, evaluation_with_sorry)

    print("-" * 80)
    print("Dataset Overview:")
    print(f"   Unique lean_code problems: {total_problems}")
    print("   Sample unit: part")
    print(f"   Total part-round records: {stats['observed_total_records']}")
    print(f"   Total parts: {len(stats['all_parts'])}")
    print(f"   Total rounds: {len(stats['all_rounds'])}")
    print(f"   Total valid samples: {effective['effective_total_samples']}")
    print(f"   Avg effective n: {effective['avg_effective_n']:.2f}")
    print(f"   Min effective n: {effective['min_effective_n']}")
    print(f"   Max effective n: {effective['max_effective_n']}")
    print("   Part aggregation rule: a part is counted successful if any round is successful")

    print("\nSuccess Sample Statistics:")
    print(
        f"   Per-record success (success=True): {stats['observed_original_success_count']} "
        f"({stats['observed_original_success_count'] / stats['observed_total_records'] * 100:.2f}%)"
    )
    print(
        f"   Per-record with-sorry success: {stats['observed_with_sorry_success_count']} "
        f"({stats['observed_with_sorry_success_count'] / stats['observed_total_records'] * 100:.2f}%)"
    )
    print(
        f"   Per-record new success from sorry: {stats['observed_only_sorry_count']} "
        f"({stats['observed_only_sorry_count'] / stats['observed_total_records'] * 100:.2f}%)"
    )
    print(
        f"   Part-level original success: {effective['effective_original_success_count']} "
        f"({effective['effective_original_success_count'] / effective['effective_total_samples'] * 100:.2f}%)"
    )
    print(
        f"   Part-level with-sorry success: {effective['effective_with_sorry_success_count']} "
        f"({effective['effective_with_sorry_success_count'] / effective['effective_total_samples'] * 100:.2f}%)"
    )
    print(
        f"   Part-level with sorry new success: {effective['effective_only_sorry_count']} "
        f"({effective['effective_only_sorry_count'] / effective['effective_total_samples'] * 100:.2f}%)"
    )
    print("-" * 80)

    print("\nPass@k Comparison:")
    print(f"{'Metric':<12} | {'Raw (%)':<12} | {'With-Sorry (%)':<15} | {'Delta':<10} | {'Valid Probs':<12}")
    print("-" * 75)

    for k in args.k_list:
        scores_original = []
        scores_with_sorry = []

        for code_key in evaluation_original.keys():
            outcomes_original = evaluation_original[code_key]
            outcomes_with_sorry = evaluation_with_sorry[code_key]

            n = len(outcomes_original)
            c_original = sum(1 for value in outcomes_original if value)
            c_with_sorry = sum(1 for value in outcomes_with_sorry if value)

            val_original = calculate_unbiased_pass_at_k(n, c_original, k)
            val_with_sorry = calculate_unbiased_pass_at_k(n, c_with_sorry, k)

            if val_original is not None:
                scores_original.append(val_original)
            if val_with_sorry is not None:
                scores_with_sorry.append(val_with_sorry)

        if scores_original and scores_with_sorry:
            avg_original = sum(scores_original) / len(scores_original)
            avg_with_sorry = sum(scores_with_sorry) / len(scores_with_sorry)
            improvement = avg_with_sorry - avg_original
            valid_count = len(scores_original)

            print(
                f"pass@{k:<7} | {avg_original * 100:05.2f}%      | "
                f"{avg_with_sorry * 100:05.2f}%         | +{improvement * 100:05.2f}%  | "
                f"{valid_count:<5}/{total_problems:<5}"
            )
        else:
            print(f"pass@{k:<7} | N/A          | N/A             | N/A        | 0    /{total_problems:<5}")

    print("-" * 75)
    print("\nNotes:")
    print("1. Each part counts as one sample; round2/3 are treated as retries for the same sample.")
    print("2. A part is marked successful if any round succeeds.")
    print("3. 'Raw' only counts success=True; 'With-Sorry' additionally counts samples with only sorry warnings.")
    print("4. Apply the standard unbiased pass@k formula using each problem's observed part-n and success count c.")


if __name__ == "__main__":
    main()
