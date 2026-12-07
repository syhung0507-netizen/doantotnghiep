"""Camera-free regression: python -B src/test_capture_alignment.py --phase before|after --experiment PATH."""
import argparse
import ast
import hashlib
import json
import shutil
import unittest
import uuid
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import capture_bridge_inspection as capture
import cv2
import numpy as np
import pcb_outline as outline


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def summary(report):
    a = report['alignment']
    return dict(evaluated=a['evaluated_candidates'], accepted=a['accepted_candidates'],
                proposed=a.get('proposed_candidates'), eligible=a.get('eligible_candidates'),
                success=a['success'], reason=a['reason'],
                registration=a['content_registration'], confirmed=a['accepted_for_pair_analysis'],
                executed=report['executed_pair_count'], counts=report['pair_counts'],
                rejection_counts=a.get('rejection_counts', {}))


def run(phase, experiment):
    batch = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:8]
    if phase == 'before':
        experiment.mkdir(parents=True, exist_ok=False)
        old_reports = sorted(capture.OUTPUT_ROOT.glob('*/report.json'))
        protected = list((ROOT/'src').glob('*.py'))
        protected = [p for p in protected if p.name not in
                     ('pcb_outline.py', 'capture_bridge_inspection.py', 'test_capture_alignment.py')]
        protected += [capture.SCOPE_PATH, capture.ALIGNMENT_REFERENCE]
        scope_source = json.loads(capture.SCOPE_PATH.read_text(encoding='utf-8'))
        protected.append(Path(scope_source['roi_json']))
        protected += [p for p in capture.OUTPUT_ROOT.rglob('*') if p.is_file()]
        save(experiment/'protected_hashes.json', {str(p): sha(p) for p in protected})
        for name in ('pcb_outline.py', 'capture_bridge_inspection.py'):
            shutil.copyfile(ROOT/'src'/name, experiment/('before_'+name))
        save(experiment/'inputs.json', [dict(run=p.parent.name,
             image=str(p.parent/('original'+Path(json.loads(p.read_text(encoding='utf-8'))['captured_source']).suffix)))
             for p in old_reports])
    inputs = json.loads((experiment/'inputs.json').read_text(encoding='utf-8'))
    rows = []
    for item in inputs:
        result = capture.inspect_capture(item['image'], output_root=experiment/phase/item['run'])
        report = result['report']
        assert report['reported_pair_count'] == 29
        if not report['alignment']['accepted_for_pair_analysis']:
            assert report['executed_pair_count'] == 0
            assert report['aligned_image_available'] is False
            assert report['outputs']['aligned_image'] is None
            assert not (Path(result['output_dir'])/'aligned.png').exists()
            assert report['pair_counts']['insufficient_data'] == 29
            assert all(r['methods'] == [] and r['status'] == 'insufficient_data' for r in report['pairs'])
        else:
            assert report['alignment']['success'] and report['alignment']['content_registration']['passed']
            assert report['executed_pair_count'] == 29
        if phase == 'after':
            assert report['coordinate_compatibility']['compatible']
            assert report['coordinate_compatibility']['width'] == report['coordinate_compatibility']['height'] == 2258
            assert report['covered_roi_ids'] == list(range(1, 30))
            assert report['diagnostics']['images']
            for artifact in report['diagnostics']['images'].values():
                assert (Path(result['output_dir'])/artifact['path']).is_file()
            candidates = report['alignment']['candidates']
            assert len(candidates) == report['alignment']['unique_candidates']
            assert all(len(c['corners_original']) == 4 and 'aspect_ratio' in c for c in candidates)
            assert all(c['reasons'] for c in candidates if c['status'] == 'rejected')
            if report['alignment']['success']:
                assert Path(report['outputs']['board_crop_image']).is_file()
                assert Path(report['outputs']['rectified_candidate_image']).is_file()
            if report['alignment']['accepted_for_pair_analysis']:
                assert '11_roi_comparison_reference_left' in report['diagnostics']['images']
        row = dict(run=item['run'], output_dir=result['output_dir'], **summary(report))
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    save(experiment/('before.json' if phase == 'before' else 'after_'+batch+'.json'), rows)
    if phase == 'after':
        protected = json.loads((experiment/'protected_hashes.json').read_text(encoding='utf-8'))
        assert all(sha(Path(p)) == digest for p, digest in protected.items()), 'Protected file changed'
        before = json.loads((experiment/'before.json').read_text(encoding='utf-8'))
        save(experiment/('comparison_'+batch+'.json'), [dict(run=b['run'], before=b, after=a) for b, a in zip(before, rows)])
        # The independent content verifier's implementation must remain unchanged.
        def verifier(path):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            return ast.dump(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'verify_alignment'))
        assert verifier(experiment/'before_pcb_outline.py') == verifier(ROOT/'src/pcb_outline.py')
        lines = ['# Offline PCB alignment regression', '',
                 'All inputs are preserved original captures. No camera or GUI was used.', '',
                 '| Input run | Evaluated before/after | Accepted before/after | Eligible after | Confirmed before/after | Executed before/after |',
                 '|---|---:|---:|---:|---|---:|']
        for b, a in zip(before, rows):
            lines.append(f"| {a['run']} | {b['evaluated']}/{a['evaluated']} | {b['accepted']}/{a['accepted']} | {a['eligible']} | {b['confirmed']}/{a['confirmed']} | {b['executed']}/{a['executed']} |")
            if b['confirmed'] and a['confirmed']:
                old = json.loads((Path(b['output_dir'])/'report.json').read_text(encoding='utf-8'))
                new = json.loads((Path(a['output_dir'])/'report.json').read_text(encoding='utf-8'))
                assert old['pairs'] == new['pairs'], 'Reference pair results changed'
                assert old['alignment']['content_registration'] == new['alignment']['content_registration']
        lines += ['', '## Per-input evidence', '']
        for b, a in zip(before, rows):
            lines += [f"### {a['run']}", '', f"Before: {b['reason']}",
                      f"After: {a['reason']}",
                      'Content registration: '+json.dumps(a['registration']),
                      'Rejection counts (a candidate may fail multiple photometric checks): '+json.dumps(a['rejection_counts']),
                      f"Artifacts: `{Path(a['output_dir']).relative_to(experiment).as_posix()}/alignment/`", '']
        lines += ['## Limits and invariants', '',
                  f"Confirmed inputs after the change: {sum(r['confirmed'] for r in rows)}/{len(rows)}. Rejected inputs are not analyzed for solder bridges.",
                  'The reference capture retains exactly the same ORB metrics and all 29 pair results.',
                  'All protected source/configuration files and previous capture artifacts match their baseline SHA-256 hashes.',
                  'ORB/RANSAC verification, ambiguity and geometry limits are unchanged. Edge contrast uses the absolute per-edge median difference at the same 1.5/5 limits; signed differences remain logged.',
                  'Hough lines are distributed over the full field of view; selection prioritizes minimum/mean edge support before area.',
                  'Candidate selection is outline-based; a content-verification failure still stops all pair analysis.',
                  'Candidate records retain the first early geometry rejection; duplicate proposals are counted on their first unique candidate.', '',
                  '## Commands', '', '```powershell',
                  f'python -B src/test_capture_alignment.py --phase before --experiment {experiment.relative_to(ROOT).as_posix()}',
                  'python -B src/test_capture_alignment.py --unit',
                  f'python -B src/test_capture_alignment.py --phase after --experiment {experiment.relative_to(ROOT).as_posix()}',
                  '```', '',
                  'The before command was executed before source edits; its source snapshots are stored alongside this report.',
                  'Use a new experiment directory for a new baseline. Each inspection writes an exclusive timestamp/UUID directory.']
        report_path = experiment/('comparison_'+batch+'.md')
        with report_path.open('x', encoding='utf-8') as handle:
            handle.write('\n'.join(lines)+'\n')
        print('Comparison report: '+str(report_path))
        print('PASS: pair-analysis gates, diagnostic artifacts, protected source files and old results.')


class SelectionChecks(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((500, 500, 3), np.uint8)
        self.large = np.float32([[80, 80], [380, 80], [380, 380], [80, 380]])
        self.small = np.float32([[90, 90], [370, 90], [370, 370], [90, 370]])

    @staticmethod
    def measured(points, gray, distance, reasons):
        return dict(accepted=True, area_fraction=float(cv2.contourArea(points)/gray.size),
                    edge_support=[1.]*4, outside_minus_inside=[10.]*4)

    def detect(self, proposals):
        with patch.object(outline, '_proposals', return_value=iter((p, 'controlled_test') for p in proposals)), \
             patch.object(outline, '_measure', side_effect=self.measured):
            return outline.detect_outline(self.image, output_size=(200, 200))

    def test_aspect_ratio_filtered_before_final_selection(self):
        wide = np.float32([[40, 80], [440, 80], [440, 340], [40, 340]])
        _, report = self.detect([wide, self.large])
        self.assertTrue(report['success'])
        self.assertEqual(report['selected_candidate_id'], 2)
        self.assertFalse(report['candidates'][0]['rectification_attempted'])
        self.assertIn('aspect ratio', report['candidates'][0]['reasons'][0])

    def test_rectification_rejection_tries_next_candidate(self):
        original = outline.rectify_board
        calls = []
        def rectify(*args):
            calls.append(args)
            if len(calls) == 1:
                raise ValueError('Controlled first-candidate failure')
            return original(*args)
        with patch.object(outline, 'rectify_board', side_effect=rectify):
            _, report = self.detect([self.large, self.small])
        self.assertTrue(report['success'])
        self.assertEqual([a['success'] for a in report['rectification_attempts']], [False, True])
        self.assertEqual(report['selected_candidate_id'], 2)

    def test_all_rectifications_rejected_fail_safely(self):
        with patch.object(outline, 'rectify_board', side_effect=ValueError('Controlled failure')):
            diagnostics, report = self.detect([self.large, self.small])
        self.assertFalse(report['success'])
        self.assertEqual(len(report['rectification_attempts']), 2)
        self.assertNotIn('07_board_aligned', diagnostics)

    def test_ambiguity_still_rejected(self):
        left = np.float32([[30, 100], [220, 100], [220, 290], [30, 290]])
        right = left + np.float32([240, 0])
        _, report = self.detect([left, right])
        self.assertFalse(report['success'])
        self.assertIn('Ambiguous', report['reason'])
        self.assertEqual(report['rectification_attempts'], [])

    def test_duplicates_counted_on_first_unique_candidate(self):
        _, report = self.detect([self.large, self.large])
        self.assertEqual(report['proposed_candidates'], 2)
        self.assertEqual(report['unique_candidates'], 1)
        self.assertEqual(report['candidates'][0]['duplicate_proposals'], 1)

    def test_early_rejection_has_coordinates_ratio_and_reason(self):
        tiny = np.float32([[20, 20], [40, 20], [40, 40], [20, 40]])
        with patch.object(outline, '_proposals', return_value=iter([(tiny, 'controlled_test')])):
            _, report = outline.detect_outline(self.image, output_size=(200, 200))
        self.assertEqual(report['evaluated_candidates'], 0)
        self.assertEqual(report['unique_candidates'], 1)
        self.assertEqual(report['candidates'][0]['reasons'], ['AREA_OR_CONVEXITY'])
        self.assertEqual(report['candidates'][0]['aspect_ratio'], 1.)
        self.assertEqual(len(report['candidates'][0]['corners_original']), 4)

    def test_photometric_thresholds_still_reject_no_contrast(self):
        reasons = []
        metrics = outline._measure(self.large, self.image[:, :, 0], np.zeros((500, 500)), reasons)
        self.assertFalse(metrics['accepted'])
        self.assertEqual(reasons, ['MIN_EDGE_CONTRAST', 'MEAN_EDGE_CONTRAST'])

    def test_bright_and_dark_boards_use_same_contrast_limits(self):
        for inside, outside in ((30, 200), (200, 30)):
            gray = np.full((500, 500), outside, np.uint8)
            gray[80:381, 80:381] = inside
            reasons = []
            metrics = outline._measure(self.large, gray, np.zeros((500, 500)), reasons)
            self.assertTrue(metrics['accepted'])
            self.assertEqual(reasons, [])
            self.assertEqual(metrics['edge_contrast_magnitude'], [170.]*4)

    def test_no_contours_fails_without_rectified_pixels(self):
        diagnostics, report = outline.detect_outline(self.image, output_size=(200, 200))
        self.assertFalse(report['success'])
        self.assertEqual(report['proposal_statistics']['contours_found'], 0)
        self.assertEqual(report['failure_code'], 'NO_QUADRILATERAL_PROPOSAL')
        self.assertNotIn('07_board_aligned', diagnostics)

    def test_non_square_contour_is_not_forced_into_roi_coordinates(self):
        image = np.full((600, 800, 3), 30, np.uint8)
        image[100:450, 100:700] = 200
        diagnostics, report = outline.detect_outline(image, output_size=(260, 260))
        self.assertFalse(report['success'])
        self.assertGreater(report['proposed_candidates'], 0)
        self.assertNotIn('07_board_aligned', diagnostics)

    def test_detect_and_rectify_shifted_slightly_rotated_board(self):
        # Known synthetic geometry tests detection, never supplies production corners.
        reference = np.full((260, 260, 3), 180, np.uint8)
        rng = np.random.default_rng(123)
        for x, y in rng.integers(25, 235, size=(80, 2)):
            cv2.circle(reference, (int(x), int(y)), 3, (40, 40, 40), -1)
        corners = outline.order_corners(cv2.boxPoints(((490, 280), (260, 260), 8)))
        transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [259, 0], [259, 259], [0, 259]]), corners)
        image = cv2.warpPerspective(reference, transform, (800, 600), borderValue=(30, 30, 30))
        diagnostics, report = outline.detect_outline(image, output_size=(260, 260))
        self.assertTrue(report['success'], report['reason'])
        self.assertEqual(diagnostics['07_board_aligned'].shape, reference.shape)
        self.assertLess(np.max(np.linalg.norm(np.array(report['corners_original'])-corners, axis=1)), 8.)
        self.assertTrue(outline.verify_alignment(diagnostics['07_board_aligned'], reference)['passed'])
        self.assertFalse(outline.verify_alignment(np.ascontiguousarray(np.rot90(reference, 2)), reference)['passed'])

    def test_frozen_roi_reference_provenance(self):
        scope = capture.detector.technical_scope(capture.SCOPE_PATH)
        compatibility = capture.validate_coordinate_reference(scope, capture.ALIGNMENT_REFERENCE)
        self.assertEqual(compatibility['width'], 2258)
        self.assertEqual(compatibility['covered_roi_ids'], list(range(1, 30)))
        self.assertEqual(compatibility['excluded_roi_ids'], [30, 31, 32])
        with patch.object(capture.detector, 'digest', return_value='wrong-reference-hash'):
            with self.assertRaises(ValueError):
                capture.validate_coordinate_reference(scope, capture.ALIGNMENT_REFERENCE)

    def test_pair_analysis_requires_outline_and_content_confirmation(self):
        detector = capture.detector
        scope = dict(pairs=[dict(pair_id=f'P_{i}', roi_ids=[i, i+1]) for i in range(29)], rois=[])
        for geometry_ok, content_ok in ((False, False), (True, False), (True, True)):
            with self.subTest(geometry=geometry_ok, content=content_ok), \
                 patch.object(detector, 'detect_outline', return_value=(
                     {'07_board_aligned': self.image} if geometry_ok else {}, {'success': geometry_ok})), \
                 patch.object(detector, 'verify_alignment', return_value={'passed': content_ok}) as verify, \
                 patch.object(detector, 'analyze_aligned_pair', return_value=({}, {})) as analyze:
                aligned, _, alignment, results = detector.predict(self.image, self.image, scope, dict(canonical_size=[500, 500]))
                self.assertEqual(alignment['accepted_for_pair_analysis'], geometry_ok and content_ok)
                self.assertEqual(analyze.call_count, 29 if geometry_ok and content_ok else 0)
                self.assertEqual(verify.call_count, 1 if geometry_ok else 0)
                if not (geometry_ok and content_ok):
                    self.assertIsNone(aligned)
                    self.assertTrue(all(r['status'] == 'insufficient_data' and r['methods'] == [] for _, r in results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit', action='store_true')
    parser.add_argument('--phase', choices=('before', 'after'))
    parser.add_argument('--experiment', type=Path)
    args = parser.parse_args()
    if args.unit:
        unittest.main(argv=[__file__], verbosity=2)
    else:
        if not args.phase or not args.experiment:
            parser.error('--phase and --experiment are required unless --unit is used')
        run(args.phase, args.experiment.resolve())
