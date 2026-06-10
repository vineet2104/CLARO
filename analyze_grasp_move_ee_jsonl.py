#!/usr/bin/env python3
import argparse
import json
import math
from collections import Counter, defaultdict


def safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


def safe_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def phi_coefficient(tp, fp, fn, tn):
    """
    Binary correlation coefficient for:
      x = grasp_success
      y = move_ee_success

    Table:
                     move_ee_success    move_ee_fail
      grasp_success       tp                fp
      grasp_fail          fn                tn
    """
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0:
        return 0.0
    return (tp * tn - fp * fn) / denom


def load_jsonl(path):
    records = []
    bad_lines = 0

    with open(path, "r") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                bad_lines += 1
                print(f"[WARN] Could not parse line {line_idx}")

    return records, bad_lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl_path", type=str)
    parser.add_argument(
        "--grasp-success-threshold",
        type=int,
        default=1,
        help="Episode is grasp-success if grasp_successes >= this value. Default: 1",
    )
    parser.add_argument(
        "--pos-thresh-cm",
        type=float,
        default=10.0,
        help="Position failure threshold in cm. Default: 10.0",
    )
    parser.add_argument(
        "--orn-thresh-deg",
        type=float,
        default=10.0,
        help="Orientation failure threshold in degrees. Default: 10.0",
    )
    parser.add_argument(
        "--print-failure-episodes",
        action="store_true",
        help="Print episodes where move_ee failed or grasp failed.",
    )
    args = parser.parse_args()

    records, bad_lines = load_jsonl(args.jsonl_path)

    if not records:
        print("No valid records found.")
        return

    counts = Counter()
    grouped = defaultdict(list)

    pos_failure_count = 0
    pos_failure_and_grasp_fail_count = 0

    orn_failure_count = 0
    orn_failure_and_grasp_fail_count = 0
    orn_failure_and_grasp_fail_targets = []

    pos_failure_targets = []
    orn_failure_targets = []

    for r in records:
        ep = safe_int(r.get("episode", -1), -1)

        grasp_successes = safe_int(r.get("grasp_successes", 0), 0)
        grasp_attempts = safe_int(r.get("grasp_attempts", 0), 0)

        grasp_success = grasp_successes >= args.grasp_success_threshold
        grasp_fail = not grasp_success

        move_ee_fail = bool(r.get("move_ee_failure", False))
        move_ee_success = not move_ee_fail

        max_pos_cm = safe_float(r.get("move_ee_max_pos_error_cm", 0.0))
        max_orn_deg = safe_float(r.get("move_ee_max_orn_error_deg", 0.0))
        move_ee_failure_count = safe_int(r.get("move_ee_failure_count", 0))
        move_ee_call_count = safe_int(r.get("move_ee_call_count", 0))

        move_ee_errors = r.get("move_ee_errors", [])

        pos_failure = any(
            safe_float(e.get("pos_error_cm", 0.0)) > args.pos_thresh_cm
            for e in move_ee_errors
        )

        orn_failure = any(
            safe_float(e.get("orn_error_deg", 0.0)) > args.orn_thresh_deg
            for e in move_ee_errors
        )

        if pos_failure:
            pos_failure_count += 1
            pos_failure_targets.append({
                "episode": ep,
                "target_name": r.get("target_name"),
                "grasp_fail": grasp_fail,
                "max_pos_error_cm": max_pos_cm,
                "max_orn_error_deg": max_orn_deg,
                "fail_reason": r.get("fail_reason"),
            })

            if grasp_fail:
                pos_failure_and_grasp_fail_count += 1

        if orn_failure:
            orn_failure_count += 1
            orn_failure_targets.append({
                "episode": ep,
                "target_name": r.get("target_name"),
                "grasp_fail": grasp_fail,
                "max_pos_error_cm": max_pos_cm,
                "max_orn_error_deg": max_orn_deg,
                "fail_reason": r.get("fail_reason"),
            })

            if grasp_fail:
                orn_failure_and_grasp_fail_count += 1
                orn_failure_and_grasp_fail_targets.append({
                    "episode": ep,
                    "target_name": r.get("target_name"),
                    "max_orn_error_deg": max_orn_deg,
                    "max_pos_error_cm": max_pos_cm,
                    "fail_reason": r.get("fail_reason"),
                })

        if grasp_fail and move_ee_fail:
            key = "grasp_fail__move_ee_fail"
        elif grasp_success and move_ee_success:
            key = "grasp_success__move_ee_success"
        elif grasp_fail and move_ee_success:
            key = "grasp_fail__move_ee_success"
        elif grasp_success and move_ee_fail:
            key = "grasp_success__move_ee_fail"
        else:
            key = "unknown"

        counts[key] += 1

        grouped["all_max_pos_cm"].append(max_pos_cm)
        grouped["all_max_orn_deg"].append(max_orn_deg)
        grouped["all_move_ee_failure_count"].append(move_ee_failure_count)
        grouped["all_move_ee_call_count"].append(move_ee_call_count)
        grouped["all_grasp_attempts"].append(grasp_attempts)
        grouped["all_grasp_successes"].append(grasp_successes)

        if grasp_success:
            grouped["grasp_success_max_pos_cm"].append(max_pos_cm)
            grouped["grasp_success_max_orn_deg"].append(max_orn_deg)
        else:
            grouped["grasp_fail_max_pos_cm"].append(max_pos_cm)
            grouped["grasp_fail_max_orn_deg"].append(max_orn_deg)

        if move_ee_fail:
            grouped["move_ee_fail_grasp_successes"].append(grasp_successes)
            grouped["move_ee_fail_grasp_attempts"].append(grasp_attempts)
        else:
            grouped["move_ee_success_grasp_successes"].append(grasp_successes)
            grouped["move_ee_success_grasp_attempts"].append(grasp_attempts)

        if pos_failure:
            grouped["pos_failure_grasp_fail"].append(int(grasp_fail))
            grouped["pos_failure_max_pos_cm"].append(max_pos_cm)
            grouped["pos_failure_max_orn_deg"].append(max_orn_deg)

        if orn_failure:
            grouped["orn_failure_grasp_fail"].append(int(grasp_fail))
            grouped["orn_failure_max_pos_cm"].append(max_pos_cm)
            grouped["orn_failure_max_orn_deg"].append(max_orn_deg)

        if args.print_failure_episodes and (grasp_fail or move_ee_fail or pos_failure or orn_failure):
            print(
                f"[episode {ep}] "
                f"target={r.get('target_name')} "
                f"grasp_success={grasp_success} "
                f"move_ee_fail={move_ee_fail} "
                f"pos_failure={pos_failure} "
                f"orn_failure={orn_failure} "
                f"grasp_successes={grasp_successes} "
                f"grasp_attempts={grasp_attempts} "
                f"max_pos={max_pos_cm:.2f}cm "
                f"max_orn={max_orn_deg:.2f}deg "
                f"fail_reason={r.get('fail_reason')}"
            )

    n = len(records)

    gf_mf = counts["grasp_fail__move_ee_fail"]
    gs_ms = counts["grasp_success__move_ee_success"]
    gf_ms = counts["grasp_fail__move_ee_success"]
    gs_mf = counts["grasp_success__move_ee_fail"]

    grasp_success_total = gs_ms + gs_mf
    grasp_fail_total = gf_ms + gf_mf
    move_ee_success_total = gs_ms + gf_ms
    move_ee_fail_total = gs_mf + gf_mf

    phi = phi_coefficient(
        tp=gs_ms,
        fp=gs_mf,
        fn=gf_ms,
        tn=gf_mf,
    )

    print("\n==============================")
    print("Grasp vs move_ee correlation")
    print("==============================")
    print(f"JSONL: {args.jsonl_path}")
    print(f"Valid episodes: {n}")
    print(f"Bad lines: {bad_lines}")

    print("\n2x2 counts:")
    print(f"1. grasp fail    + move_ee fail    : {gf_mf:4d} / {n} = {pct(gf_mf, n):5.1f}%")
    print(f"2. grasp success + move_ee success : {gs_ms:4d} / {n} = {pct(gs_ms, n):5.1f}%")
    print(f"3. grasp fail    + move_ee success : {gf_ms:4d} / {n} = {pct(gf_ms, n):5.1f}%")
    print(f"4. grasp success + move_ee fail    : {gs_mf:4d} / {n} = {pct(gs_mf, n):5.1f}%")

    print("\nMarginals:")
    print(f"grasp success episodes  : {grasp_success_total:4d} / {n} = {pct(grasp_success_total, n):5.1f}%")
    print(f"grasp fail episodes     : {grasp_fail_total:4d} / {n} = {pct(grasp_fail_total, n):5.1f}%")
    print(f"move_ee success episodes: {move_ee_success_total:4d} / {n} = {pct(move_ee_success_total, n):5.1f}%")
    print(f"move_ee fail episodes   : {move_ee_fail_total:4d} / {n} = {pct(move_ee_fail_total, n):5.1f}%")

    print("\nConditional rates:")
    print(f"P(move_ee fail | grasp fail)    = {pct(gf_mf, grasp_fail_total):5.1f}%")
    print(f"P(move_ee fail | grasp success) = {pct(gs_mf, grasp_success_total):5.1f}%")
    print(f"P(grasp fail | move_ee fail)    = {pct(gf_mf, move_ee_fail_total):5.1f}%")
    print(f"P(grasp fail | move_ee success) = {pct(gf_ms, move_ee_success_total):5.1f}%")

    print("\nPosition/orientation failure analysis:")
    print(f"1. Number of pos failures: {pos_failure_count}")
    print(
        f"2. P(grasp fail | pos failure): "
        f"{pct(pos_failure_and_grasp_fail_count, pos_failure_count):.1f}% "
        f"({pos_failure_and_grasp_fail_count}/{pos_failure_count})"
    )

    print(f"3. Number of orn failures: {orn_failure_count}")
    print(
        f"4. P(grasp fail | orn failure): "
        f"{pct(orn_failure_and_grasp_fail_count, orn_failure_count):.1f}% "
        f"({orn_failure_and_grasp_fail_count}/{orn_failure_count})"
    )

    print("\n5. Targets where orn failed and grasp failed:")
    if len(orn_failure_and_grasp_fail_targets) == 0:
        print("None")
    else:
        for x in orn_failure_and_grasp_fail_targets:
            print(
                f"episode={x['episode']} "
                f"target={x['target_name']} "
                f"max_orn={x['max_orn_error_deg']:.2f}deg "
                f"max_pos={x['max_pos_error_cm']:.2f}cm "
                f"fail_reason={x['fail_reason']}"
            )

    print("\nCorrelation:")
    print(f"Phi coefficient between grasp_success and move_ee_success: {phi:.3f}")
    print("  +1 means strongly aligned, 0 means weak/no binary relation, -1 means opposite.")

    print("\nMovement error stats:")
    print(f"avg max pos error        : {mean(grouped['all_max_pos_cm']):.2f} cm")
    print(f"avg max orn error        : {mean(grouped['all_max_orn_deg']):.2f} deg")
    print(f"avg move_ee failure count: {mean(grouped['all_move_ee_failure_count']):.2f}")
    print(f"avg move_ee call count   : {mean(grouped['all_move_ee_call_count']):.2f}")

    print("\nMovement error grouped by grasp result:")
    print(f"grasp success avg max pos: {mean(grouped['grasp_success_max_pos_cm']):.2f} cm")
    print(f"grasp fail    avg max pos: {mean(grouped['grasp_fail_max_pos_cm']):.2f} cm")
    print(f"grasp success avg max orn: {mean(grouped['grasp_success_max_orn_deg']):.2f} deg")
    print(f"grasp fail    avg max orn: {mean(grouped['grasp_fail_max_orn_deg']):.2f} deg")

    print("\nGrasp stats grouped by move_ee result:")
    print(f"move_ee success avg grasp attempts : {mean(grouped['move_ee_success_grasp_attempts']):.2f}")
    print(f"move_ee fail    avg grasp attempts : {mean(grouped['move_ee_fail_grasp_attempts']):.2f}")
    print(f"move_ee success avg grasp successes: {mean(grouped['move_ee_success_grasp_successes']):.2f}")
    print(f"move_ee fail    avg grasp successes: {mean(grouped['move_ee_fail_grasp_successes']):.2f}")

    print("\nPos failure stats:")
    print(f"pos failure avg max pos: {mean(grouped['pos_failure_max_pos_cm']):.2f} cm")
    print(f"pos failure avg max orn: {mean(grouped['pos_failure_max_orn_deg']):.2f} deg")

    print("\nOrn failure stats:")
    print(f"orn failure avg max pos: {mean(grouped['orn_failure_max_pos_cm']):.2f} cm")
    print(f"orn failure avg max orn: {mean(grouped['orn_failure_max_orn_deg']):.2f} deg")

    print("\nInterpretation hints:")
    if gf_ms > 0:
        print("- grasp_fail + move_ee_success means motion converged, but grasp itself failed. This points more to grasp quality/contact/geometry.")
    if gf_mf > 0:
        print("- grasp_fail + move_ee_fail means control failure may be contributing to grasp failure.")
    if gs_mf > 0:
        print("- grasp_success + move_ee_fail means the object was grasped even though at least one motion exceeded the move_ee threshold.")
    if orn_failure_and_grasp_fail_count > 0:
        print("- orn_failure + grasp_fail target list above is useful for checking whether bad object geometry or bad grasp orientation causes failures.")


if __name__ == "__main__":
    main()