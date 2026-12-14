"""Two fixed research recipes. PS02 is a new calibrated stochastic extension."""
PS01 = 'ps01_ga_ema_moment_stage'
PS02 = 'ps02_ga_ema_moment_ou'
METHODS = (PS01, PS02)
LABELS = {PS01: 'PS01_GA_EMA_MOMENT_STAGE', PS02: 'PS02_GA_EMA_MOMENT_OU'}
INTEGRATORS = {PS01: 'ga_ema_moment_stage', PS02: 'ga_ema_moment_stage_ou'}
PARAMETERS = dict(beta=.9, kappa=1., strength=.75, guide_scale=1.75, window_size=3,
    c_initial=1., c_min=1e-4, c_max=4., gaussian_seed_offset=741103,
    raw_cfg_scale=1.5, cfg_channels=3, extra_model_forwards=0, extra_reference_replays=0,
    alignment='unchanged_GA01_data_coordinate_windows_and_weak_axis_fallback',
    memory='raw_start_EMA; ell,Q; raw_joint_and_branch_pairs; commit_after_finite_accept',
    alpha='lambda*phi(kappa*h)', eta='h/[3*(Q/ell+h)]; acceptance uses lambda*eta',
    tau='h^3*(1-alpha)*clip(c_raw,1e-4,4); no additional lambda factor',
    probe='FP64 mean((raw_start-previous_raw_endpoint)*previous_xi)/actual_previous_nu',
    ou='Y+gain*(1-T)*(T*raw_endpoint-Y)+nu*xi; gain=-expm1(-tau/2)',
    nu='(1-T)*sqrt(-expm1(-tau)); cast once to state dtype before draw/probe cache',
    terminal='q_endpoint=0; keep deterministic stage drift; skip probe and OU draw',
    strength_zero='explicit raw Heun bypass; no alignment, EMA, probe or RNG',
    algorithm_randomness='PS01 none; PS02 private Gaussian all four conditional channels')

def integrator_for(method):
    return INTEGRATORS[method]
