"""Post-seal scoring only. This file never calls the image detector.

python -B src/evaluate_blind_solder_bridge_test.py --session SESSION_DIR --expected-seal-sha256 HASH --answers PRIVATE_ANSWERS.json

Answer JSON, managed separately by the human tester:
{
  "schema_version": 1, "verified": true, "held_out_from_detector": true,
  "verification_note": "How independent labels were verified",
  "session_id": "session ID printed by init",
  "trials": [
    {"trial_id": "actual sealed trial ID", "input_sha256": "actual image hash",
     "board_label": "OK or NG", "board_label_verified": true,
     "pair_labels": [{"pair_id": "actual scoped pair ID",
                      "label": "bridge or no_bridge or unknown", "verified": true}]}
  ]
}
Absent/unknown/unverified pair truth is unscored. Do not infer all 29 pair
labels from a board label. NG may contain out-of-scope bridges/other defects.
Statistics count verified pin-pair events, not unique physical solder blobs.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def verify_session(session, expected_hash):
    """Verify frozen artifacts before the answer-key file is opened."""
    session = Path(session).resolve()
    if (session/'.writer.lock').exists():
        raise ValueError('Session operation still running; cannot evaluate.')
    seal_path = session/'SESSION_SEAL.json'
    if not seal_path.is_file():
        raise ValueError('Seal all trials before evaluating; answer key has not been opened.')
    if digest(seal_path) != expected_hash.lower():
        raise ValueError('Session seal differs from independently recorded fingerprint.')
    seal = read_json(seal_path)
    if not seal.get('detection_closed') or seal.get('expected_trial_count') != len(seal['trials']):
        raise ValueError('Session closure/count invalid.')
    lock_path = session/'PROTOCOL_LOCK.json'
    if digest(lock_path) != seal['protocol_lock_sha256']:
        raise ValueError('Protocol lock changed after sealing.')
    lock = read_json(lock_path)
    if set(lock['files']) != {'protocol.json', 'technical_scope.json', 'alignment_reference.png'}:
        raise ValueError('Unexpected protocol artifact set.')
    for name, expected in lock['files'].items():
        if digest(session/name) != expected:
            raise ValueError('Frozen protocol artifact changed.')
    protocol = read_json(session/'protocol.json')
    scope = read_json(session/'technical_scope.json')
    if protocol['session_id'] != seal['session_id']:
        raise ValueError('Protocol/session ID mismatch.')
    expected_ids = {p['pair_id'] for p in scope['pairs']}
    if len(expected_ids) != 29:
        raise ValueError('Expected exactly 29 frozen pair IDs.')
    trials = {}
    for entry in seal['trials']:
        trial_id = entry['trial_id']
        if trial_id in trials or Path(trial_id).name != trial_id or not trial_id.startswith('T_'):
            raise ValueError('Invalid/duplicate sealed trial ID.')
        trial = session/trial_id
        trial_seal = trial/'TRIAL_SEAL.json'
        if digest(trial_seal) != entry['trial_seal_sha256']:
            raise ValueError('Trial seal changed.')
        manifest = read_json(trial_seal)
        actual = {p.relative_to(trial).as_posix(): digest(p) for p in sorted(trial.rglob('*'))
                  if p.is_file() and p.name != 'TRIAL_SEAL.json'}
        if actual != manifest['files']:
            raise ValueError('Trial output changed after prediction.')
        result = read_json(trial/'result.json')
        if (result['trial_id'] != trial_id or result['session_id'] != seal['session_id'] or
                result['input_sha256'] != entry['input_sha256'] or
                result['protocol_lock_sha256'] != seal['protocol_lock_sha256']):
            raise ValueError('Trial binding to input/protocol failed.')
        if {r['pair_id'] for r in result['pairs']} != expected_ids or len(result['pairs']) != 29:
            raise ValueError('Trial must report all 29 frozen pairs.')
        if any(r['status'] not in ('bridge_candidate', 'no_connection_observed', 'insufficient_data') for r in result['pairs']):
            raise ValueError('Unknown prediction state.')
        trials[trial_id] = result
    expected_children = {'protocol.json', 'technical_scope.json', 'alignment_reference.png', 'PROTOCOL_LOCK.json', 'SESSION_SEAL.json'} | set(trials)
    if {p.name for p in session.iterdir()} != expected_children:
        raise ValueError('Session artifact set changed after closure.')
    return seal, trials


def score_truth(seal, trials, answers):
    if answers.get('schema_version') != 1:
        raise ValueError('Unsupported answer-key schema_version.')
    if answers.get('verified') is not True or answers.get('held_out_from_detector') is not True or not answers.get('verification_note', '').strip():
        raise ValueError('Independent verified, held-out labels and verification note required.')
    if answers.get('session_id') != seal['session_id']:
        raise ValueError('Answer session ID mismatch.')
    truth = {}
    for row in answers['trials']:
        trial_id = row['trial_id']
        if trial_id not in trials or trial_id in truth:
            raise ValueError('Unknown or duplicate answer trial.')
        if row['input_sha256'] != trials[trial_id]['input_sha256']:
            raise ValueError('Truth image hash differs from sealed input.')
        if row['board_label'] not in ('OK', 'NG') or row.get('board_label_verified') is not True:
            raise ValueError('Each board needs an independently verified OK/NG label.')
        truth[trial_id] = row
    if set(truth) != set(trials):
        raise ValueError('Answers must identify every sealed trial; no trial may be silently dropped.')
    boards = Counter(row['board_label'] for row in truth.values())
    counts = Counter()
    rows = []
    for trial_id, result in trials.items():
        labels = {}
        known_ids = {p['pair_id'] for p in result['pairs']}
        for label in truth[trial_id].get('pair_labels', []):
            pair_id = label['pair_id']
            if pair_id not in known_ids or pair_id in labels or label['label'] not in ('bridge', 'no_bridge', 'unknown'):
                raise ValueError('Invalid, out-of-scope or duplicate pair truth.')
            if truth[trial_id]['board_label'] == 'OK' and label['label'] == 'bridge' and label.get('verified') is True:
                raise ValueError('Conflicting verified board/pair truth.')
            labels[pair_id] = label
        for pair in result['pairs']:
            status = pair['status']
            supplied = labels.get(pair['pair_id'], {})
            actual = supplied.get('label', 'unknown') if supplied.get('verified') is True else 'unknown'
            if status == 'insufficient_data':
                counts['insufficient_data_total'] += 1
            if actual == 'unknown':
                outcome = 'unscored_unknown_truth'
            elif actual == 'bridge':
                if status == 'bridge_candidate':
                    outcome = 'true_positive_candidate'
                elif status == 'no_connection_observed':
                    outcome = 'missed_no_connection'
                else:
                    outcome = 'abstained_on_bridge'
            else:
                outcome = ('false_alarm' if status == 'bridge_candidate' else
                           'no_connection_on_verified_negative' if status == 'no_connection_observed' else
                           'abstained_on_no_bridge')
            counts[outcome] += 1
            rows.append(dict(trial_id=trial_id, pair_id=pair['pair_id'], predicted_status=status,
                             verified_pair_truth=actual, comparison=outcome))
    summary = dict(sample_count=len(trials), samples_OK=boards['OK'], samples_NG=boards['NG'],
                   total_pair_observations=len(rows), true_positive_bridge_candidates=counts['true_positive_candidate'],
                   missed_bridge_no_connection=counts['missed_no_connection'],
                   insufficient_on_verified_bridge=counts['abstained_on_bridge'],
                   missed_including_insufficient=counts['missed_no_connection']+counts['abstained_on_bridge'],
                   false_alarms=counts['false_alarm'], insufficient_data_total=counts['insufficient_data_total'],
                   insufficient_on_verified_no_bridge=counts['abstained_on_no_bridge'],
                   no_connection_on_verified_no_bridge=counts['no_connection_on_verified_negative'],
                   unscored_unknown_pair_truth=counts['unscored_unknown_truth'],
                   independently_scored_pair_observations=len(rows)-counts['unscored_unknown_truth'])
    summary['verified_bridge_pair_events'] = sum(row['verified_pair_truth'] == 'bridge' for row in rows)
    summary['verified_no_bridge_pair_events'] = sum(row['verified_pair_truth'] == 'no_bridge' for row in rows)
    summary['unique_input_image_count'] = len({result['input_sha256'] for result in trials.values()})
    if summary['independently_scored_pair_observations'] == 0:
        for key in ('true_positive_bridge_candidates', 'missed_bridge_no_connection',
                    'insufficient_on_verified_bridge', 'missed_including_insufficient', 'false_alarms',
                    'insufficient_on_verified_no_bridge', 'no_connection_on_verified_no_bridge'):
            summary[key] = None
    return summary, rows


def evaluate(session, expected_hash, answers_path, output_root):
    session, answers_path = Path(session).resolve(), Path(answers_path).resolve()
    # Prediction closure is checked BEFORE opening the private key.
    seal, trials = verify_session(session, expected_hash)
    if answers_path.is_relative_to(session):
        raise ValueError('The tester must keep answer keys outside the detection session.')
    answers = read_json(answers_path)
    summary, rows = score_truth(seal, trials, answers)
    now = datetime.now().astimezone()
    output = Path(output_root).resolve()/seal['session_id']/now.strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    with (output/'pair_comparisons.csv').open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(schema_version=1, operation='post_seal_blind_test_comparison',
                  session_id=seal['session_id'], session_seal_sha256=expected_hash.lower(),
                  answer_sha256=digest(answers_path), verification_note=answers['verification_note'],
                  summary=summary, comparison_unit='verified trial/pin-pair event, not unique physical solder blobs',
                  missed_policy='Report no-connection misses separately; conservative missed_including_insufficient also counts abstentions on known bridges.',
                  limitations=['Pair truth is not inferred from a board OK/NG label.',
                               'Unknown/unverified pair truth is excluded from TP/FP/miss calculations.',
                               'Out-of-scope bridges/other board defects are not automatically counted as in-scope misses.',
                               'Human verification flags are declarations, not independently validated by software.',
                               'Counts on this held-out batch do not establish generalized accuracy.'], comparisons=rows)
    with (output/'comparison_report.json').open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
    md = ['# Post-seal blind test comparison', '', 'Pair labels are independent, verified human references.', '',
          '| Count | Value |', '|---|---:|']+[f'| {key} | {value} |' for key, value in summary.items()]
    md += ['', 'Counts describe verified pin-pair events. Insufficient data is reported separately and never treated as OK.',
           'No generalized accuracy or out-of-scope bridge sensitivity is inferred.']
    (output/'comparison_report.md').write_text('\n'.join(md)+'\n', encoding='utf-8')
    print(f'Comparison: {output}\nSummary: {summary}')
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--expected-seal-sha256', required=True, help='Fingerprint recorded independently when seal was executed.')
    parser.add_argument('--answers', type=Path, required=True, help='Private verified key; never supplied to detector.')
    parser.add_argument('--output-root', type=Path, default=ROOT/'results'/'blind_solder_bridge_evaluation')
    args = parser.parse_args()
    try:
        evaluate(args.session, args.expected_seal_sha256, args.answers, args.output_root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
