BASE='base_heun'
L01='l01_observation_statistic'
PC01='pc01_pece_base'
PC02='pc02_pece_l01'
PC03='pc03_raw_accel_l01'
PRED='pc01_pred_only'
BD01='bd01_alignment_predictor'
BD02='bd02_alignment_feedback'
# Only needed to import the old loop's unused lag implementation for parity.
L03='l03_normalized_response'
LR01='lr01_stage_lag_response'
CONTROLS=(BASE,L01,PC01,PC02,PC03,PRED)
CANDIDATES=(BD01,BD02)
METHODS=CONTROLS+CANDIDATES
LABELS={BASE:'BASE_HEUN',L01:'L01_OBSERVATION_STATISTIC',PC01:'PC01_PECE_BASE',
        PC02:'PC02_PECE_L01',PC03:'PC03_RAW_ACCEL_L01',PRED:'PC01_PRED_ONLY',
        BD01:'BD01_ALIGNMENT_PREDICTOR',BD02:'BD02_ALIGNMENT_FEEDBACK'}
PARAMETERS=dict(guide_scale=1.75,kappa=1.,cold_start='original_Heun2',
    history='previous_accepted_start; pre-compensation predictor and feedback coordinates separately registered',
    pc03='raw_AM3_plus_L01_trapezoid',pred_only='PC01_predictor_with_eta_zero',
    algorithm_randomness='none',solver_selection='per_recipe',
    bd01='refined_history_prediction_raw_history_feedback',
    bd02='raw_history_prediction_refined_history_feedback',
    representation='stage_drift_compensated_heun')

def integrator_for(method):
    if method not in METHODS:raise ValueError('Unknown recipe')
    return {PC03:'raw_am3_l01_trap',PRED:'ab2_pred_heun',PC01:'pece_ab2_am3',PC02:'pece_ab2_am3',
            BD01:'b_align_predict',BD02:'b_align_feedback'}.get(method,'heun')

def parent_for(method):
    return {PC03:PC02,PRED:PC01,PC01:BASE,PC02:L01,BD01:PC03,BD02:PC03}.get(method,method)

def base_for(method):
    return BASE if method in (BASE,PC01,PRED) else L01
