"""Two new recipes; no old-method quality reruns or node-dependent switching."""
GP01 = 'gp01_g02_raw_stage_drift'
GA01 = 'ga01_window_branch_raw_stage_drift'
METHODS = (GP01, GA01)
LABELS = {GP01: 'GP01_G02_RAW_STAGE_DRIFT', GA01: 'GA01_WINDOW_BRANCH_RAW_STAGE_DRIFT'}
INTEGRATORS = {GP01: 'g02_raw_pc03', GA01: 'g02_window_branch_raw_pc03'}
PARAMETERS = dict(guide_scale=1.75, kappa=1., window_size=3,
    raw_cfg_scale=1.5, cfg_channels=3, parent='original_G02_component_axis',
    stage='unchanged_PC03_raw_predictor_and_raw_AM3_acceptance',
    branch='GA01_only: finite_window_past_minus_instant_anchor; filtered_radial; off_static_axis3',
    branch_weak_axis='retain_unprojected_first3_increment',
    branch_fourth_channel='exact_parent_increment_copy',
    branch_contrast_gate='zero_contrast_returns_parent; cfg1_is_not_a_zero_contrast_condition',
    cold='both_stages_zero_alignment_when_frozen_history_empty',
    terminal='q_endpoint_zero; raw_stage_feedback_retained',
    history='raw_joint_and_raw_branch_pairs; frozen_per_interval; atomic_commit_once',
    algorithm_randomness='none', extra_model_forwards=0, extra_reference_replays=0)


def integrator_for(method):
    return INTEGRATORS[method]
