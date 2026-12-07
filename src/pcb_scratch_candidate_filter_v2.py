"""Structure-evidence-only policy; preserve previously generated fragments.

V1 remains unchanged. Geometric remeasurement is diagnostic because a short
piece can belong to a long scratch interrupted at a copper crossing.
"""
from pcb_scratch_candidate_filter_experiment import CandidateFilterConfig
from pcb_scratch_candidate_filter_experiment import filter_candidate as measure_candidate


def filter_candidate(query,clean,holes_canonical,candidate,query_noise,clean_noise,config=None):
    record=measure_candidate(query,clean,holes_canonical,candidate,query_noise,clean_noise,config)
    record['diagnostic_reasons_v1']=record['reasons'].copy()
    record['reasons']=[r for r in record['reasons'] if r in (
        'concentric_arc_with_observed_annular_edge','sustained_clean_edge_without_novel_center')]
    record['remove']=bool(record['reasons'])
    record['policy']='structure_evidence_only; geometry and continuity remain diagnostics'
    return record
