"""Calibrate CounterCredit and export blinded crop-review records."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random


def load_rollouts(directory, trajectories_per_question):
    questions = json.loads((directory / 'questions.json').read_text())
    questions_by_id = {row['doc_id']: row['problem'] for row in questions}
    if len(questions_by_id) != len(questions):
        raise ValueError('The diagnostic manifest has duplicate question IDs')
    with (directory / 'rollouts.jsonl').open() as stream:
        rollouts = [json.loads(line) for line in stream]
    expected = {(question, sample) for question in questions_by_id for sample in range(trajectories_per_question)}
    observed = Counter((row['doc_id'], row['sample']) for row in rollouts)
    if observed != Counter(expected):
        raise ValueError(f'Incomplete rollout cohort: expected {len(expected)} rows, found {len(rollouts)}')
    return questions_by_id, rollouts


def calculate_scores(rollouts, num_patches, calibration):
    null_scores = []
    for row in rollouts:
        for call in row['calls']:
            if call.get('probe_status') != 'scored':
                continue
            random_scores = call['u_random']
            expected = num_patches + int(calibration)
            if len(random_scores) != expected:
                raise ValueError(f'Expected {expected} random probes per scored call')
            reference = sum(random_scores[:num_patches]) / num_patches
            decision = call['u_real'] - call['u_now']
            call['main_q'] = min(decision, call['u_real'] - reference)
            if calibration:
                null_scores.append(min(decision, random_scores[-1] - reference))
    return null_scores


def rates_by_threshold(null_scores, minimum, target_rate):
    if not null_scores:
        raise ValueError('Calibration requires scored calls with an independent replacement patch')
    thresholds = sorted({minimum, *(step / 100 for step in range(math.ceil(100 * minimum), 101))})
    curve = []
    for threshold in thresholds:
        passed = sum(score > threshold for score in null_scores)
        curve.append({'epsilon': threshold, 'passed': passed, 'rate': passed / len(null_scores)})
    chosen = next(row['epsilon'] for row in curve if row['rate'] <= target_rate)
    return chosen, curve


def compute_rewards(rollouts, epsilon, gamma, cap):
    for row in rollouts:
        paid = 0.0
        for call in row['calls']:
            if 'main_q' not in call:
                continue
            previous = paid
            if row['correct'] and call['main_q'] > epsilon:
                paid = min(cap, paid + gamma * (call['main_q'] - epsilon))
            call['main_capped_reward'] = paid - previous
        row['paid_reward'] = paid


def credit_summary(rollouts, cap):
    stats_by_stratum = defaultdict(Counter)
    for row in rollouts:
        calls = [call for call in row['calls'] if call['status'] in ('success', 'failed')]
        rewards = [call['main_capped_reward'] for call in calls if 'main_capped_reward' in call]
        for stratum in ('all', f"correct={int(row['correct'])},calls={len(calls)}"):
            stats = stats_by_stratum[stratum]
            stats['trajectories'] += 1
            stats['calls'] += len(calls)
            stats['scored_calls'] += len(rewards)
            stats['multiple_scored'] += len(rewards) >= 2
            stats['nonzero_local'] += bool(rewards) and max(rewards) - min(rewards) > 1e-12
            stats['reached_cap'] += row['paid_reward'] >= cap
    return {key: {**stats, 'local_signal_fraction': stats['nonzero_local'] / stats['trajectories']}
            for key, stats in sorted(stats_by_stratum.items())}


def blinded_reviews(directory, destination, rollouts, questions, limit, seed):
    rng = random.Random(seed)
    strata = defaultdict(list)
    for row in rollouts:
        successes = [call for call in row['calls'] if call['status'] == 'success']
        if len(successes) >= 2:
            strata[row['correct'], len(successes)].append((row, successes))
    for group in strata.values():
        rng.shuffle(group)
    selection = []
    active = list(sorted(strata))
    while active and len(selection) < limit:
        rng.shuffle(active)
        for key in active[:limit - len(selection)]:
            selection.append(strata[key].pop())
        active = [key for key in active if strata[key]]

    packets, mapping = [], []
    for row, calls in selection:
        path = directory / 'trajectories' / f"{row['doc_id']}_{row['sample']}"
        prior = [str(path / 'resized_image.jpg')]
        for call in calls:
            turn = call['turn_index'] + 1
            crop = path / f'observation_{turn}_resized_image.jpg'
            if not crop.is_file() or any(not Path(image).is_file() for image in prior):
                raise FileNotFoundError(path)
            code = hashlib.sha256(f"{seed}:{row['doc_id']}:{row['sample']}:{turn}".encode()).hexdigest()[:20]
            packets.append({'review_id': code, 'question': questions[row['doc_id']],
                            'previous_observations': json.dumps(prior), 'crop': str(crop), 'label': ''})
            mapping.append({'review_id': code, 'doc_id': row['doc_id'], 'sample': row['sample'], 'turn': turn})
            prior.append(str(crop))
    rng.shuffle(packets)
    for filename in ('reviewer-1.csv', 'reviewer-2.csv', 'adjudication.csv'):
        with (destination / filename).open('x', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['review_id', 'question', 'previous_observations', 'crop', 'label'])
            writer.writeheader()
            if filename != 'adjudication.csv':
                writer.writerows(packets)
    (destination / 'review-mapping.json').write_text(json.dumps(mapping, indent=2) + '\n')
    return {'trajectories': len(selection), 'actions': len(packets)}


def training_round_means(rollouts, epsilon):
    by_count = defaultdict(list)
    for row in rollouts:
        rewards = [call['main_capped_reward'] for call in row['calls'] if 'main_capped_reward' in call]
        if rewards:
            by_count[len(rewards)].append(rewards)
    return {
        'epsilon': epsilon,
        'means': {count: [sum(column) / len(column) for column in zip(*values)]
                  for count, values in sorted(by_count.items())},
        'trajectory_counts': {count: len(values) for count, values in sorted(by_count.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--epsilon', type=float, default=0.05)
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--false-verification-limit', type=float, default=0.03)
    parser.add_argument('--trajectories-per-question', type=int, default=8)
    parser.add_argument('--random-patches', type=int, default=3)
    parser.add_argument('--reviews', type=int, default=0)
    parser.add_argument('--training-round-priors', action='store_true',
                        help='Estimate round means from this frozen training cohort using the given epsilon')
    args = parser.parse_args()
    if args.calibrate and args.training_round_priors:
        parser.error('Calibration and round priors use different data cohorts')
    directory = args.directory.resolve()
    questions, rows = load_rollouts(directory, args.trajectories_per_question)
    null_scores = calculate_scores(rows, args.random_patches, args.calibrate)
    epsilon = args.epsilon
    report = {'questions': len(questions), 'trajectories': len(rows)}
    calls = [call for row in rows for call in row['calls']]
    report['probe_worker_seconds'] = sum(call.get('probe_seconds', 0) for call in calls)
    report['probe_conditions'] = sum(call.get('probe_conditions', 0) for call in calls)
    if args.calibrate:
        epsilon, curve = rates_by_threshold(null_scores, args.epsilon, args.false_verification_limit)
        report['null_calibration'] = {'samples': len(null_scores), 'threshold_curve': curve}
    report['epsilon'] = epsilon
    compute_rewards(rows, epsilon, gamma=0.5, cap=0.7)
    report['strata'] = credit_summary(rows, cap=0.7)
    if args.training_round_priors:
        priors = training_round_means(rows, epsilon)
        (directory / 'round-reward-means.json').write_text(json.dumps(priors, indent=2) + '\n')
    if args.reviews:
        review_dir = directory / 'crop-review'
        review_dir.mkdir(exist_ok=True)
        report['review_packet'] = blinded_reviews(directory, review_dir, rows, questions, args.reviews, seed=42)
    output = directory / 'diagnostics-summary.json'
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(output)
    print(json.dumps({'output': str(output), 'epsilon': epsilon, **report['strata']['all']}))


if __name__ == '__main__':
    main()
