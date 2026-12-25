# Scan of scores

34 functions, 3 runs each, tests by claude-sonnet-5-6.

Every line is a question for a person, not a verdict: the code, the test or the
documentation may be wrong. Read first what comes back in every run. Remarks that
seem to make the same point are shown once, in the words of the first run; the
saved test files hold all of them. Agreement does not show that a function is
correct.

| Function | Runs that disagree | Suspicions in every run | In some runs |
|---|---|---|---|
| `continuous.interval_impl.interval_score` | 3 of 3 | 3 | 0 |
| `continuous.hydro_impl.nse` | 3 of 3 | 2 | 0 |
| `continuous.interval_impl.quantile_interval_score` | 3 of 3 | 2 | 0 |
| `dynamics.energetics_impl.energy_components_lat_lon` | 3 of 3 | 1 | 4 |
| `dynamics.energetics_impl.energy_exchanges_lat_lon` | 3 of 3 | 1 | 3 |
| `probability.brier_impl.brier_score_for_ensemble` | 3 of 3 | 1 | 1 |
| `continuous.correlation.correlation_impl.spearmanr` | 3 of 3 | 1 | 0 |
| `plotdata.rev_impl.relative_economic_value_from_rates` | 3 of 3 | 0 | 2 |
| `plotdata.rev_impl.relative_economic_value` | 3 of 3 | 0 | 1 |
| `continuous.standard_impl.percent_within_x` | 2 of 3 | 1 | 1 |
| `continuous.quantile_loss_impl.quantile_score` | 2 of 3 | 1 | 0 |
| `continuous.consistent_impl.consistent_expectile_score` | 0 of 3 | 3 | 1 |
| `continuous.correlation.correlation_impl.pearsonr` | 0 of 3 | 2 | 1 |
| `continuous.consistent_impl.consistent_huber_score` | 0 of 3 | 2 | 0 |
| `continuous.consistent_impl.consistent_quantile_score` | 0 of 3 | 2 | 0 |
| `continuous.hydro_impl.pbias` | 0 of 3 | 2 | 0 |
| `continuous.standard_impl.mse` | 0 of 3 | 2 | 0 |
| `probability.brier_impl.brier_score` | 0 of 3 | 2 | 0 |
| `pandas.continuous.rmse` | 0 of 3 | 1 | 1 |
| `categorical.multicategorical_impl.seeps` | 0 of 3 | 1 | 0 |
| `categorical.risk_matrix_impl.risk_matrix_score` | 0 of 3 | 1 | 0 |
| `continuous.standard_impl.multiplicative_bias` | 0 of 3 | 1 | 0 |
| `pandas.continuous.mae` | 0 of 3 | 1 | 0 |
| `pandas.continuous.mse` | 0 of 3 | 1 | 0 |
| `probability.auc_impl.roc_auc` | 0 of 3 | 1 | 0 |
| `continuous.hydro_impl.kge` | 0 of 3 | 0 | 1 |
| `continuous.standard_impl.rmse` | 0 of 3 | 0 | 1 |
| `continuous.correlation.correlation_impl.anomaly_correlation_coefficient` | 0 of 3 | 0 | 0 |
| `continuous.flip_flop_impl.flip_flop_index` | 0 of 3 | 0 | 0 |
| `continuous.standard_impl.additive_bias` | 0 of 3 | 0 | 0 |
| `continuous.standard_impl.mae` | 0 of 3 | 0 | 0 |
| `continuous.standard_impl.mean_error` | 0 of 3 | 0 | 0 |
| `probability.crps_impl.crps_for_ensemble` | 0 of 3 | 0 | 0 |
| `probability.crps_impl.tw_crps_for_ensemble` | 0 of 3 | 0 | 0 |

## Said of several functions

One correction or one answer may settle each of these groups.

Stated wrongly, the author thinks, of 5 functions:

- `continuous.interval_impl.quantile_interval_score`, **3 of 3** the Returns section says the Dataset has the dimensions specified in `dims`, I would expect a reference to `reduce_dims`/`preserve_dims`, because the signature has no `dims` argument.
- `continuous.quantile_loss_impl.quantile_score`, **3 of 3** the Returns section refers to dimensions "specified in `dims`" and to `dims` being `None`, I would expect `reduce_dims`/`preserve_dims`, because the signature has no `dims` argument.
- `continuous.consistent_impl.consistent_expectile_score`, **3 of 3** the Returns section refers to `dims` and "`dims` is `None`", I would expect `reduce_dims`/`preserve_dims`, since the signature has no `dims` argument.
- `continuous.consistent_impl.consistent_huber_score`, **3 of 3** the Returns section says "If `dims` is `None`", I would expect "if neither `reduce_dims` nor `preserve_dims` is supplied", because there is no `dims` argument.
- `continuous.consistent_impl.consistent_quantile_score`, **3 of 3** the Returns section refers to an argument `dims` ("If `dims` is `None`"), but the signature has only `reduce_dims` and `preserve_dims`, so it should name those.

Stated wrongly, the author thinks, of 3 functions:

- `pandas.continuous.rmse`, **3 of 3** the Returns section states a pandas.Series containing one number, but the example returns np.float64; I would expect the return type to be documented as a float scalar, since all dimensions are reduced.
- `pandas.continuous.mae`, **3 of 3** the Returns section says a pandas.Series is returned, but the example shows np.float64, so I would expect the return type to be documented as a float scalar.
- `pandas.continuous.mse`, **3 of 3** the Returns section says a pandas.Series containing one number, but the example shows np.float64; I would expect the documented return type to be a float scalar, since all dimensions are reduced.

Not settled, of 6 functions:

- `continuous.quantile_loss_impl.quantile_score`, **3 of 3** handling of NaN in fcst or obs is not stated; should missing pairs be skipped in the mean or should NaN propagate to the result?
- `continuous.consistent_impl.consistent_expectile_score`, **3 of 3** a NaN in fcst or obs could be skipped in the mean or make the reduced result NaN; which should happen?
- `probability.brier_impl.brier_score`, **2 of 3** the treatment of NaN in fcst or obs is not stated, so should such pairs be left out of the mean or make the result NaN?
- `pandas.continuous.rmse`, **3 of 3** missing values (NaN) in fcst or obs could be skipped or could make the result NaN; which is intended?
- `continuous.standard_impl.rmse`, **3 of 3** NaN in fcst or obs is not addressed, so should missing pairs be skipped in the mean or should they make the result NaN?
- `continuous.standard_impl.additive_bias`, **3 of 3** a NaN in fcst or obs could be skipped (mean of the remaining pairs) or propagated to the result, so which should happen?

Not settled, of 3 functions:

- `continuous.standard_impl.mse`, **1 of 3** fcst and obs with only partly overlapping coordinate labels when dimensions are reduced, should the score use just the shared labels or should this be an error?
- `continuous.standard_impl.rmse`, **2 of 3** For fcst and obs with only partly overlapping coordinate labels outside preserve_dims="all", should the score use the intersection or reject the inputs?
- `continuous.standard_impl.mean_error`, **1 of 3** fcst and obs whose coordinate labels only partly overlap, should the score use just the shared labels or reject the inputs when preserve_dims is not 'all'?

Not settled, of 3 functions:

- `pandas.continuous.rmse`, **2 of 3** Series with the same length but differently ordered or partly different indexes could be paired by label or by position; which is intended, and what happens to unmatched labels?
- `pandas.continuous.mae`, **3 of 3** Series whose index labels are reordered or only partly overlap: should pairs be matched by label or by position, and what happens to unmatched labels?
- `pandas.continuous.mse`, **3 of 3** pairing of series with differently ordered or partly overlapping indexes is not stated; should values be matched by index label or by position, and what happens to unmatched labels?

Not settled, of 3 functions:

- `pandas.continuous.rmse`, **1 of 3** missing values: should a pair containing NaN be dropped from the mean (and from n), or should the result be NaN?
- `pandas.continuous.mae`, **3 of 3** missing values in fcst or obs: should a pair containing NaN be skipped from both the sum and n, or should the result be NaN?
- `pandas.continuous.mse`, **3 of 3** missing values are not addressed; should a NaN in either series be dropped from the mean (and from n), or should the result be NaN?

## `continuous.interval_impl.interval_score`

Tests disagree in 3 of 3 runs:

```text
run 1: test_mean_over_time[kwargs0]
run 1: test_mean_over_location[kwargs1]
run 2: test_reduce_time_keep_location[kwargs0]
and 3 more tests with the same message
    TypeError: Supplied dimensions 'time' must be an iterable of strings, not a string itself.

run 1: test_mean_over_time[kwargs1]
run 1: test_mean_over_location[kwargs0]
run 2: test_reduce_time_keep_location[kwargs1]
and 2 more tests with the same message
    TypeError: Supplied dimensions 'location' must be an iterable of strings, not a string itself.
```

Stated wrongly, the author thinks:

- **3 of 3** the under-prediction penalty uses 1(y < q_u), I would expect 1(y > q_u), because Gneiting & Raftery penalise observations above the upper quantile and (y - q_u) would otherwise give a negative penalty.
- **3 of 3** alpha is called the "confidence level" equal to 1 - interval_range, I would expect "significance (non-coverage) level", because interval_range is itself described as the confidence level.
- **3 of 3** preserve_dims="all" is said to give "the quantile score at each point", I would expect the interval score and its penalty components, because that is what this function returns.

Not settled:

- **2 of 3** handling of NaN in obs or forecasts is not stated; should NaN points be skipped or propagated, and should the width penalty still count a point whose observation is missing?
- **1 of 3** handling of NaN in forecasts or observations is not stated; should such points be dropped from all components and the total together, dropped per component, or make the mean NaN?

## `continuous.hydro_impl.nse`

Tests disagree in 3 of 3 runs:

```text
run 1: test_preserve_all_raises_key_error
run 1: test_single_sample_raises_index_error
run 2: test_preserve_all_raises_key_error
and 3 more tests with the same message
    scores.utils.DimensionError:

run 2: test_negative_weights_signal_user_warning
run 3: test_negative_weights_flagged
    ValueError:
```

Stated wrongly, the author thinks:

- **3 of 3** the examples call nse(obs, fcst, ...), expected nse(fcst, obs, ...), because the signature puts fcst first and the printed values use the variance of the synthetic forecast (x0,y0 would be 0.585, not 0.7118).
- **3 of 3** the pseudocode says n / 0 = -Inf if n == 0, expected -Inf if n != 0, because it contradicts the NaN line and the Raises section.

Not settled:

- **3 of 3** with weights, is the obs mean in the denominator weighted or unweighted?
- **3 of 3** with is_angular=True, is the obs mean arithmetic or circular, and is the obs-minus-mean difference wrapped?

## `continuous.interval_impl.quantile_interval_score`

Tests disagree in 3 of 3 runs:

```text
run 1: test_station_preserved[kwargs0]
run 1: test_time_preserved[kwargs1]
    TypeError: Supplied dimensions 'time' must be an iterable of strings, not a string itself.

run 1: test_station_preserved[kwargs1]
run 1: test_time_preserved[kwargs0]
run 1: test_one_dimensional_weights_station_preserved
    TypeError: Supplied dimensions 'station' must be an iterable of strings, not a string itself.

run 2: test_reduce_over_location
    TypeError: Supplied dimensions 'location' must be an iterable of strings, not a string itself.

run 3: test_broadcast_scalar_quantiles
    scores.utils.DimensionError: Dimensions ['time'] of data object are not subset to the dimensions [].
```

Stated wrongly, the author thinks:

- **3 of 3** `preserve_dims="all"` is said to give "the quantile score at each point", I would expect "the quantile interval score", because that is what this function computes and the quantile score is a different quantity.

Not settled:

- **2 of 3** how a NaN observation with valid forecasts is treated, since the width needs no observation but the penalties do; should that point be dropped from every component and the total, or still count towards the mean interval width?
- **1 of 3** A missing obs leaves the width computable but the other penalties unknown; should every component and total be averaged over the same complete cases, or may the width include that point?

1 more under "Said of several functions".

## `dynamics.energetics_impl.energy_components_lat_lon`

Tests disagree in 3 of 3 runs:

```text
run 1: test_custom_variable_and_coordinate_names
run 2: test_custom_variable_and_coordinate_names
run 3: test_custom_names_give_same_values
    AttributeError: 'Dataset' object has no attribute 'longitude'

run 2: test_internal_uses_moist_heat_capacity
    [0]: 1.1754980079681276 (ACTUAL), 1.1675 (DESIRED)
    [1]: 1.1754980079681276 (ACTUAL), 1.1675 (DESIRED)
    ACTUAL: array([1.175498, 1.175498])

run 3: test_zero_liquid_and_ice_do_not_change_result
    AssertionError: expected [1.04065812e+23 1.04065812e+23], got components [array([1.05369378e+24, 1.09584153e+24]), array([1.17935967e+23, 1.17935967e+23]), array([1.56055003e+22, 1.56055003e+22]), array([5.20183342e+21, 5.20183342e+21]), array([8.32293348e+18, 8.32293348e+18])]
```

Stated wrongly, the author thinks:

- **3 of 3** potential energy is stated as (1/g) times the integral of z_s*Phi_s, but I expect p_s*Phi_s (Trenberth et al. 2002), because z_s is itself the surface geopotential, the product does not give energy, and surface pressure would go unused.
- **2 of 3** Returns is stated as a 2D array of time series, I would expect extra level or latitude and longitude dimensions to be documented, because preserve_vertical and preserve_horizontal keep them.
- **1 of 3** preserve_vertical is said to apply "area weighting" in the vertical, I would expect pressure-thickness (dp/g) weighting, because pressure levels have no area.
- **1 of 3** Kinetic (vertical) = int w^2/2 on pressure levels, but I expect no such term in a hydrostatic budget (or w explicitly in m/s), because pressure-level vertical velocity is usually in Pa/s, which does not give J/kg.
- **1 of 3** Internal uses C_pd(1-q) + C_pv q even though liquid and ice fractions are accepted, but I expect dry fraction 1-q-q_l-q_i plus condensate heat capacities, because otherwise condensate is counted as dry air.

Not settled:

- **3 of 3** units of the level coordinate and of w are not stated; is level in Pa or hPa (converted internally or not), and is w in m/s or a pressure velocity in Pa/s?
- **3 of 3** the equations omit condensate; when liquid or ice mass fractions are supplied, how should they enter the internal and latent energies (dry fraction, heat capacities, sign and size of the latent heat of fusion)?

## `dynamics.energetics_impl.energy_exchanges_lat_lon`

Tests disagree in 3 of 3 runs:

```text
run 1: test_absolute_magnitude[meridional]
    [0]: 10.195446157409034 (ACTUAL), 100.0 (DESIRED)
    [1]: 10.195446157409034 (ACTUAL), 100.0 (DESIRED)
    [2]: 10.195446157409034 (ACTUAL), 100.0 (DESIRED)

run 1: test_absolute_magnitude[zonal]
    [0]: 10.195892151744811 (ACTUAL), 100.0 (DESIRED)
    [1]: 10.195892151744811 (ACTUAL), 100.0 (DESIRED)
    [2]: 10.195892151744811 (ACTUAL), 100.0 (DESIRED)

run 1: test_custom_names_give_same_result
run 2: test_custom_variable_and_dimension_names
run 3: test_custom_names_give_same_result
    AttributeError: 'Dataset' object has no attribute 'time'

run 2: test_zonal_flow_matches_analytic_integral[0-628792496393.403]
    [0]: 3205387497598322.0 (ACTUAL), 3.143962481967015e+16 (DESIRED)
    [1]: 3205387497598322.0 (ACTUAL), 3.143962481967015e+16 (DESIRED)
    [2]: 3205387497598322.0 (ACTUAL), 3.143962481967015e+16 (DESIRED)

run 2: test_zonal_flow_matches_analytic_integral[1--628792496393.403]
    [0]: -3205430863357536.0 (ACTUAL), -3.143962481967015e+16 (DESIRED)
    [1]: -3205430863357536.0 (ACTUAL), -3.143962481967015e+16 (DESIRED)
    [2]: -3205430863357536.0 (ACTUAL), -3.143962481967015e+16 (DESIRED)

run 2: test_zonal_flow_matches_analytic_integral[2-314396248196.7015]
    [0]: 1602693748799161.0 (ACTUAL), 1.5719812409835076e+16 (DESIRED)
    [1]: 1602693748799161.0 (ACTUAL), 1.5719812409835076e+16 (DESIRED)
    [2]: 1602693748799161.0 (ACTUAL), 1.5719812409835076e+16 (DESIRED)

run 2: test_zonal_flow_matches_analytic_integral[3--314396248196.7015]
    [0]: -1602715431678768.2 (ACTUAL), -1.5719812409835076e+16 (DESIRED)
    [1]: -1602715431678768.2 (ACTUAL), -1.5719812409835076e+16 (DESIRED)
    [2]: -1602715431678768.2 (ACTUAL), -1.5719812409835076e+16 (DESIRED)

run 2: test_meridional_flow_matches_analytic_integral[0-533735647893.8819]
    [0]: 2720836530195949.5 (ACTUAL), 2.6686782394694092e+16 (DESIRED)
    [1]: 2720836530195949.5 (ACTUAL), 2.6686782394694092e+16 (DESIRED)
    [2]: 2720836530195949.5 (ACTUAL), 2.6686782394694092e+16 (DESIRED)

run 2: test_meridional_flow_matches_analytic_integral[1--533735647893.8819]
    [0]: -2721525922612715.0 (ACTUAL), -2.6686782394694092e+16 (DESIRED)
    [1]: -2721525922612715.0 (ACTUAL), -2.6686782394694092e+16 (DESIRED)
    [2]: -2721525922612715.0 (ACTUAL), -2.6686782394694092e+16 (DESIRED)

run 2: test_meridional_flow_matches_analytic_integral[2-266867823946.94095]
    [0]: 1360418265097974.5 (ACTUAL), 1.3343391197347046e+16 (DESIRED)
    [1]: 1360418265097974.5 (ACTUAL), 1.3343391197347046e+16 (DESIRED)
    [2]: 1360418265097974.5 (ACTUAL), 1.3343391197347046e+16 (DESIRED)

run 2: test_meridional_flow_matches_analytic_integral[3--266867823946.94095]
    [0]: -1360762961306357.5 (ACTUAL), -1.3343391197347046e+16 (DESIRED)
    [1]: -1360762961306357.5 (ACTUAL), -1.3343391197347046e+16 (DESIRED)
    [2]: -1360762961306357.5 (ACTUAL), -1.3343391197347046e+16 (DESIRED)

run 2: test_descending_latitude_gives_same_physical_result
    ValueError: Inconsistent ordering leading to error in latitudinal weights

run 2: test_level_dependent_thickness_is_integrated_over_pressure
    [0]: 2404040623198741.5 (ACTUAL), 2.357971861475261e+16 (DESIRED)
    [1]: 2404040623198741.5 (ACTUAL), 2.357971861475261e+16 (DESIRED)
    [2]: 2404040623198741.5 (ACTUAL), 2.357971861475261e+16 (DESIRED)
```

Stated wrongly, the author thinks:

- **3 of 3** the integrals use dΩ dp with no 1/g, I would expect dΩ dp/g, because the mass element is dp dΩ/g and without it the results are not energy exchange rates in watts.
- **2 of 3** preserve_vertical says "area weighting" in the vertical, I would expect pressure-thickness (dp) weighting, because levels have no area.
- **2 of 3** the return is described as a "2D array" time series, I would expect a description of four named terms whose dimensions depend on the preserve and reduce_time options, because four exchanges are computed.
- **1 of 3** z - zs is assigned to kinetic-internal exchange and zs to kinetic-potential exchange, but I would expect the Taylor (2011) internal energy exchange to involve the pressure-work term (RT omega/p), because u.grad(z) on pressure levels does not by itself separate internal from potential energy.

Not settled:

- **3 of 3** the unit of the level coordinate is not stated; is it hPa converted to Pa before integrating, or used as given?
- **3 of 3** reduce_time says "integrate" over time; should this be a plain sum or a time integral, and if an integral, in seconds or another unit?

## `probability.brier_impl.brier_score_for_ensemble`

Tests disagree in 3 of 3 runs:

```text
run 1: test_custom_threshold_dim_name
    AssertionError: assert {'level', 'threshold'} == {'level'}

run 2: test_custom_threshold_dim_name
run 3: test_custom_threshold_dim_name
    AssertionError: assert ('level', 'threshold') == ('level',)
```

Stated wrongly, the author thinks:

- **3 of 3** preserve_dims='all' is said to give "the absolute error at each point" in the shape of the forecast, with forecast and observed dimensions matching precisely; I would expect the Brier score per point, without the ensemble dimension and with a threshold dimension, since obs has no ensemble dimension and the documented score is a squared error with an optional correction.
- **2 of 3** `preserve_dims='all'` says the result has the same shape as the forecast and forecast and observed dimensions must match precisely, I would expect the ensemble dimension to be removed and a threshold dimension added, because the score is computed across members and `obs` has no member dimension in the examples.

Not settled:

- **3 of 3** NaN ensemble members: should they be dropped, so that m and i count only valid members at each coordinate, or should the score at that coordinate be NaN?
- **1 of 3** NaN observations: should the score at that point be NaN (and skipped in means), or should the comparison count as a non-event (y=0)?

## `continuous.correlation.correlation_impl.spearmanr`

Tests disagree in 3 of 3 runs:

```text
run 1: test_non_xarray_input_raises_type_error
run 2: test_non_xarray_input_raises_type_error
run 3: test_non_xarray_input_raises_type_error
    AttributeError: 'numpy.ndarray' object has no attribute 'dims'. Did you mean: 'dumps'?
```

Stated wrongly, the author thinks:

- **3 of 3** `preserve_dims` says 'all' allows all dimensions to be preserved, but Raises says preserving all dimensions raises ValueError; I would expect the 'all' sentence to be removed, since a correlation needs at least one reduced dimension.

## `plotdata.rev_impl.relative_economic_value_from_rates`

Tests disagree in 3 of 3 runs:

```text
run 1: test_invalid_cost_loss_ratios_raise[ratios0]
run 1: test_invalid_cost_loss_ratios_raise[ratios1]
run 1: test_invalid_cost_loss_ratios_raise[ratios2]
and 9 more tests with the same message
    Failed: DID NOT RAISE ValueError
```

Stated wrongly, the author thinks:

- **1 of 3** Raises and Returns name the dimension 'cost_loss_ratio', but it should be the value of cost_loss_dim, because Args makes the output dimension name configurable.
- **1 of 3** Raises says a ValueError occurs if a 'cost_loss_ratio' dimension exists, but the cost_loss_dim argument is configurable; I would expect it to refer to the dimension named by cost_loss_dim, as the argument description implies.

## `plotdata.rev_impl.relative_economic_value`

Tests disagree in 3 of 3 runs:

```text
run 1: test_invalid_arguments_raise[fcst5-obs5-kwargs5]
run 2: test_invalid_arguments_raise[fcst4-obs4-kwargs4]
run 3: test_invalid_arguments_raise[fcst4-obs4-kwargs4]
    Failed: DID NOT RAISE ValueError

run 3: test_default_cost_loss_ratios_are_percentiles
    [74]: 0.0 (ACTUAL), -2.775557561562892e-16 (DESIRED)
    ACTUAL: array([-1.566667e+01, -7.333333e+00, -4.555556e+00, -3.166667e+00,
    DESIRED: array([-1.566667e+01, -7.333333e+00, -4.555556e+00, -3.166667e+00,
```

Stated wrongly, the author thinks:

- **1 of 3** cost_loss_ratios may lie anywhere in [0, 1] including the endpoints, but I would expect (0, 1) or a stated result at 0 and 1, because the equation's denominator min(a, obar) - obar*a is zero there.

Not settled:

- **3 of 3** a NaN in fcst or obs has no documented treatment; should that pair be dropped from H, F and the base rate together, should the result be NaN, or should an error be raised?
- **1 of 3** the names of the Dataset variables for probability_threshold_outputs and the equilibrium point are not stated; what should each be called?

## `continuous.standard_impl.percent_within_x`

Tests disagree in 2 of 3 runs:

```text
run 2: test_decimals_zero_is_applied
run 3: test_decimals_zero_rounds_errors
    ACTUAL: array(0.)
    DESIRED: array(50.)
```

Stated wrongly, the author thinks:

- **3 of 3** the description says values are within the threshold "(plus an optional tolerance)", but I would expect no mention of one, since neither the signature nor the equations have a tolerance parameter.
- **1 of 3** the summary says it computes the "proportion" of forecasts, but I would expect "percentage", because the equations multiply by 100 and the range is [0, 100].

## `continuous.quantile_loss_impl.quantile_score`

Tests disagree in 2 of 3 runs:

```text
run 1: test_mean_over_time[kwargs0]
    TypeError: Supplied dimensions 'time' must be an iterable of strings, not a string itself.

run 1: test_mean_over_time[kwargs1]
run 1: test_weights_along_one_dim
    TypeError: Supplied dimensions 'station' must be an iterable of strings, not a string itself.

run 3: test_partial_reduction[kwargs0-t-expected0]
    TypeError: Supplied dimensions 't' must be an iterable of strings, not a string itself.

run 3: test_partial_reduction[kwargs2-t-expected2]
    TypeError: Supplied dimensions 's' must be an iterable of strings, not a string itself.
```

Not settled:

- **1 of 3** with weights and no reduced dimension (preserve_dims="all"), should each point be the unweighted score or the score multiplied by its weight?

2 more under "Said of several functions".

## `continuous.consistent_impl.consistent_expectile_score`

Stated wrongly, the author thinks:

- **3 of 3** `preserve_dims` is described as giving "the consistent quantile score", I would expect "expectile score", since this function scores the alpha-expectile.
- **3 of 3** the citation reads "Geniting (2011)", I would expect "Gneiting (2011)", as spelled in the References section.
- **2 of 3** the example comment calls the 0.5-expectile the "median", I would expect "mean", because the 0.5-expectile is the mean and the 0.5-quantile is the median.

2 more under "Said of several functions".

## `continuous.correlation.correlation_impl.pearsonr`

Stated wrongly, the author thinks:

- **3 of 3** `preserve_dims='all'` is said to give "the absolute error at each point", but a correlation function should not return errors, and Pearson's r is undefined for a single pair (zero variance), so this text appears copied from an error metric.
- **3 of 3** Raises says preserving all dimensions is a ValueError, but the `preserve_dims` description says 'all' is allowed and returns a result shaped like the forecast; I would expect only the ValueError, since r needs more than one point.
- **1 of 3** the summary says the function works "between two xarray DataArrays", but the Raises section and `XarrayLike` signature indicate Datasets are accepted too, so the summary should say so.

Not settled:

- **3 of 3** missing values: when some points are NaN in `fcst` or `obs`, should those pairs be dropped (from both means and all sums) or should the result for that sample be NaN?

## `continuous.consistent_impl.consistent_huber_score`

Stated wrongly, the author thinks:

- **3 of 3** the description names the tuning parameter `tuning_param`, I would expect `huber_param`, because that is the argument in the signature.

Not settled:

- **3 of 3** missing values in fcst or obs: should a NaN pair be skipped when averaging, or should it make the mean NaN?

1 more under "Said of several functions".

## `continuous.consistent_impl.consistent_quantile_score`

Stated wrongly, the author thinks:

- **3 of 3** the example uses g(x) = x**2 as the "nondecreasing function g", but x**2 decreases for x < 0, so I would expect a g such as x or x**3, because with x**2 the score can be negative and is not consistent on the real line.

Not settled:

- **3 of 3** a NaN in some forecast or observation values could be skipped in the mean or make the mean NaN; which should a reduced score do?
- **1 of 3** with `weights` and no dimension reduced (preserve_dims="all"), should each pointwise score be multiplied by its weight or returned unweighted?

1 more under "Said of several functions".

## `continuous.hydro_impl.pbias`

Stated wrongly, the author thinks:

- **3 of 3** the equation 100*sum(fcst - obs)/sum(obs) is given with Moriasi et al. (2007) as a reference, but I would expect that source's PBIAS to be 100*sum(obs - sim)/sum(obs), where positive means underestimation, so the sign is reversed and the docs should say so.
- **3 of 3** the documentation says np.inf is returned where the mean of obs is 0, but by the equation a negative bias over zero gives -inf and a zero bias over zero gives NaN.

Not settled:

- **3 of 3** a NaN in only one of fcst or obs at some point could drop that pair from both sums or only from the sum where it appears; should the numerator and denominator use only jointly valid pairs?

## `continuous.standard_impl.mse`

Stated wrongly, the author thinks:

- **3 of 3** "Returns" says the result is the "mean absolute error", I would expect "mean squared error", because the function name, summary and equation all square the differences.
- **3 of 3** "Returns" says a single number with all dimensions reduced, followed by a dangling "Otherwise:", I would expect the single number to be conditional on neither reduce_dims nor preserve_dims being given, because both arguments allow dimensions to be kept.

Not settled:

- **3 of 3** NaN in fcst or obs, should those pairs be skipped (n counting only valid pairs) or should the NaN propagate to the result?

1 more under "Said of several functions".

## `probability.brier_impl.brier_score`

Stated wrongly, the author thinks:

- **3 of 3** with preserve_dims='all' "the errors will be the absolute error at each point", I would expect the squared error, because the documented equation is (forecast - observed)^2.
- **3 of 3** the equation is cited to Brier (1950), but that paper sums squared errors over all categories, so I would expect twice this value for binary events (range 0 to 2) or a note that this is the half Brier score.

Not settled:

- **1 of 3** how a missing forecast or observation affects an averaged score, so should the NaN pair be dropped from the mean (and its weight from the denominator) or make the result NaN?

1 more under "Said of several functions".

## `pandas.continuous.rmse`

Stated wrongly, the author thinks:

- **1 of 3** the summary says "from xarray or pandas objects", but the arguments and import path are pandas-only; I would expect it to mention pandas only, with xarray users directed to scores.continuous.rmse.

4 more under "Said of several functions".

## `categorical.multicategorical_impl.seeps`

Stated wrongly, the author thinks:

- **3 of 3** `obs` is described as "(e.g., precipitation forecasts in mm)", I would expect "precipitation observations in mm", because this argument holds the observed values.

Not settled:

- **3 of 3** missing climatology (NaN light_heavy_threshold) where fcst and obs are both dry, should the score be 0 (the threshold is not needed) or NaN (the point is excluded)?

## `categorical.risk_matrix_impl.risk_matrix_score`

Stated wrongly, the author thinks:

- **3 of 3** the equation says "lower" counts f_i >= p_j as exceeding (threshold in the upper category), I would expect f_i > p_j because the argument text says "lower" puts the threshold in the lower (right closed) category; the boundary tests follow the equation, so one of the two statements needs correcting.

Not settled:

- **3 of 3** NaN observations are allowed, but should a NaN in one severity category make that whole forecast case NaN (and so be left out of the mean), or should only that category's terms be dropped?

## `continuous.standard_impl.multiplicative_bias`

Stated wrongly, the author thinks:

- **3 of 3** "Will return a np.inf where the mean of obs is 0" is stated without qualification; I would expect NaN when the mean of fcst is also 0 and -inf when it is negative, because that is how 0/0 and negative/0 are defined.

Not settled:

- **3 of 3** When a value is missing (NaN) in only one of fcst or obs, should that pair be dropped from both means, or should each mean skip only its own missing values?

## `pandas.continuous.mae`

3 more under "Said of several functions".

## `pandas.continuous.mse`

3 more under "Said of several functions".

## `probability.auc_impl.roc_auc`

Stated wrongly, the author thinks:

- **3 of 3** AUC is stated to equal the probability that an event's forecast is higher than a non-event's; I would expect P(higher) + 0.5 * P(tied), because the documented average ranking gives ties half credit.

Not settled:

- **1 of 3** the weighted AUC has no formula (the documented U and rank sum are unweighted), so should each event/non-event pair be weighted by the product of its two sample weights, or by some other rule?

## `continuous.hydro_impl.kge`

Stated wrongly, the author thinks:

- **1 of 3** the example builds latitude `weights` that are never used, I would expect them to be removed, because the notes say the function takes no weights and readers may think the results are area-weighted.

## `continuous.standard_impl.rmse`

Stated wrongly, the author thinks:

- **2 of 3** "Returns" says a single number with all dimensions reduced, then "Otherwise" without any condition; I would expect "if no dimensions are preserved, a single number; otherwise ...", because the condition for the first case is missing.

2 more under "Said of several functions".
