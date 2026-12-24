# Scan of windpowerlib

12 functions, 3 runs each, tests by claude-sonnet-5-6.

Every line is a question for a person, not a verdict: the code, the test or the
documentation may be wrong. What comes back in every run is worth reading first.
Agreement does not show that a function is correct.

| Function | Runs that disagree | Runs that suspect the documentation |
|---|---|---|
| `power_curves.smooth_power_curve` | 3 of 3 | 3 of 3 |
| `density.barometric` | 1 of 3 | 3 of 3 |
| `power_output.power_curve_density_correction` | 0 of 3 | 3 of 3 |
| `temperature.linear_gradient` | 0 of 3 | 3 of 3 |
| `tools.gauss_distribution` | 0 of 3 | 3 of 3 |
| `tools.linear_interpolation_extrapolation` | 0 of 3 | 3 of 3 |
| `wind_speed.hellman` | 0 of 3 | 3 of 3 |
| `wind_speed.logarithmic_profile` | 0 of 3 | 3 of 3 |
| `density.ideal_gas` | 0 of 3 | 0 of 3 |
| `power_output.power_coefficient_curve` | 0 of 3 | 0 of 3 |
| `tools.estimate_turbulence_intensity` | 0 of 3 | 0 of 3 |
| `tools.logarithmic_interpolation_extrapolation` | 0 of 3 | 0 of 3 |

## `power_curves.smooth_power_curve`

Run 1: 0 agree, 8 disagree (`power_curves.smooth_power_curve/run_1.py`)

```text
  test_turbulence_intensity_single_point_at_centre
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_turbulence_intensity_sigma_scales_with_standard_wind_speed
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_mean_gauss_shifts_with_documented_sign
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_block_width_is_used_as_interval_length
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_wind_speed_range_limits_the_sum
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_constant_curve_is_preserved_away_from_edges
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_linear_curve_returns_value_at_shifted_mean
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_staffell_pfenninger_standard_deviation
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'
```

Stated wrongly, the author thinks:

- Staffell_Pfenninger is given as sigma = 0.6 * 0.2 * v_std, I would expect sigma = 0.6 + 0.2 * v_std, because that is the paper's formula as I recall it (please check the source).
- Staffell and Pfenninger is dated 2005, I would expect 2016, because that is when the paper of this title appeared in Energy, as I recall it.
- the optional parameter is named "turbulence intensity", I would expect "turbulence_intensity", because a name with a space cannot be written as an ordinary keyword argument.
- Nørgaard and Holttinen is dated both 1.–2.3.2004 and 2000, I would expect one consistent year (2004), because a paper's date should match its conference.

Not settled:

- P(v_i) between or beyond the supplied points is undefined, so should it be interpolated linearly, and set to zero outside the curve?

Run 2: 0 agree, 10 disagree (`power_curves.smooth_power_curve/run_2.py`)

```text
  test_result_has_documented_columns_and_wind_speeds
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_constant_power_is_preserved
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_linear_power_is_unchanged_with_zero_mean
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_positive_mean_shifts_weight_to_lower_speeds
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_sigma_is_wind_speed_times_turbulence_intensity[10.0-101.0]
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_sigma_is_wind_speed_times_turbulence_intensity[20.0-404.0]
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_single_point_power_curve[10.0-26.995483]
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_single_point_power_curve[12.0-166.22595]
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_block_width_is_the_interval_length
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_wind_speed_range_limits_the_sum
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'
```

Stated wrongly, the author thinks:

- Staffell_Pfenninger is given as sigma = 0.6 * 0.2 * v_std, I would expect sigma = 0.6 + 0.2 * v_std, as I recall the cited paper (not checked here), so I wrote no test of this method's values.
- reference [4] is dated 2005, I would expect 2016, the year I recall for Staffell and Pfenninger's bias-corrected reanalysis paper.
- the optional parameter is documented as "turbulence intensity", I would expect "turbulence_intensity", as a keyword name cannot be written directly with a space.
- reference [2] gives both a 2004 conference date and the year 2000, I would expect one consistent year.

Not settled:

- how P(v_i) is obtained between tabulated speeds and beyond the table: should it be linearly interpolated, and set to zero or held at the end value outside?

Run 3: 0 agree, 12 disagree (`power_curves.smooth_power_curve/run_3.py`)

```text
  test_result_has_documented_columns_and_input_speeds
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_turbulence_intensity_spike[10.0-199.47114]
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_turbulence_intensity_spike[8.0-10.95519]
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_turbulence_intensity_spike[12.5-21.59639]
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_mean_gauss_sign_follows_equation[11.0-181.3374]
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_mean_gauss_sign_follows_equation[9.0-18.76324]
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_block_width_is_the_interval_length
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_wind_speed_range_limits_the_sum
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_constant_power_is_preserved_far_from_edges
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_linear_power_curve[0.0-1500.0]
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_linear_power_curve[1.0-1400.0]
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'

  test_staffell_pfenninger_uses_published_standard_deviation
    AttributeError: 'numpy.ndarray' object has no attribute 'iloc'
```

Stated wrongly, the author thinks:

- Staffell_Pfenninger is given as sigma = 0.6*0.2*v_std, I would expect sigma = 0.6 + 0.2*v_std (m/s), as I recall the cited paper; the test above uses the sum.
- the keyword is documented as "turbulence intensity", I would expect "turbulence_intensity", since a Python keyword written directly cannot contain a space.
- Staffell and Pfenninger is dated 2005, I would expect 2016, the year of their Energy paper on bias-corrected reanalysis.
- Nørgaard and Holttinen is dated both 2004 (conference date) and 2000, I would expect a single year, 2004, matching the conference date.

Not settled:

- P(v_i) beyond the tabulated speeds is undefined; should it be zero, or hold the end value, especially above the last speed of a curve that ends at rated power?

## `density.barometric`

Run 1: 8 agree, 0 disagree (`density.barometric/run_1.py`)

Stated wrongly, the author thinks:

- the method is called the "barometric height equation", but I would expect that name to mean the exponential pressure-height law; the stated equation is a linear approximation with a fixed -1/8 hPa/m gradient, which loses accuracy over large height differences or far from near-surface conditions.

Not settled:

- no values are given for rho_0, T_0 and p_0 (the tests assume 1.225 kg/m³, 288.15 K and 101325 Pa); which values, including 101325 or 101330 Pa, does the author intend?

Run 2: 7 agree, 0 disagree (`density.barometric/run_2.py`)

Stated wrongly, the author thinks:

- the function is said to use "the barometric height equation", I would expect that name to mean the exponential pressure-height law, and the stated equation is instead a linear approximation with a fixed -1/8 hPa/m gradient that loses accuracy over large height differences or away from near-surface conditions.
- p_0, rho_0 and T_0 are called "ambient" values, I would expect "standard reference" values, since they are fixed normalising constants and not the conditions measured at the site.

Not settled:

- the numerical values of rho_0, T_0 and p_0 are not given; are they 1.225 kg/m³, 288.15 K and 101325 Pa, or a rounded or different reference set?
- the height datum is not stated; are pressure_height and hub_height both measured above ground, and how should pressure data referenced to sea level be supplied?

Run 3: 7 agree, 1 disagree (`density.barometric/run_3.py`)

```text
  test_standard_conditions_with_iso_reference_values
    AssertionError:
```

Stated wrongly, the author thinks:

- the function is called the "barometric height equation", but I would expect that name to mean the exponential pressure-height law, whereas the stated equation is a linear -1/8 hPa/m approximation that loses accuracy as the height difference or departure from near-ground conditions grows.
- p_0, rho_0 and T_0 are called "ambient" values, but I would expect fixed standard (reference) values, since actual ambient conditions at the site are what the inputs and result describe.

Not settled:

- the numerical values of p_0, rho_0 and T_0 are not given (the tests assume 101325 Pa, 1.225 kg/m^3 and 288.15 K); which values, including any rounding of p_0, are intended?

## `power_output.power_curve_density_correction`

Run 1: 10 agree, 0 disagree (`power_output.power_curve_density_correction/run_1.py`)

Stated wrongly, the author thinks:

- rho_0 = 1.225 kg/m³ is called the "ambient density", I would expect "standard (reference) air density", because ambient density normally means the density at the site, which here is rho_site.

Not settled:

- the documentation does not name an interpolation method, so should power between corrected curve points be interpolated linearly or in some other way?
- the zero-output limits could be the original or the density-corrected end points of the curve, so which applies to a wind speed lying between the two?

Run 2: 15 agree, 0 disagree (`power_output.power_curve_density_correction/run_2.py`)

Stated wrongly, the author thinks:

- rho_0 = 1.225 kg/m³ is called the "ambient density", I would expect "standard (reference) air density", because ambient density suggests the conditions at the site, which are rho_site.

Not settled:

- the interpolation between corrected power curve points is not stated, so should it be linear or something else?
- "zero outside the minimum and maximum wind speed given in the power curve" may mean the standard or the density-corrected curve, so which limits apply to a wind speed lying between the two?

Run 3: 15 agree, 0 disagree (`power_output.power_curve_density_correction/run_3.py`)

Stated wrongly, the author thinks:

- rho_0 = 1.225 kg/m³ is called the "ambient density", I would expect "standard (reference) air density", because ambient density normally means the local value, which here is rho_site.

Not settled:

- interpolation between power curve points is not stated. Should power between the corrected wind speeds be interpolated linearly or by another method?
- "maximum and minimum wind speed given in the power curve" could mean the standard or the density-corrected curve. Which limits decide where the power is zero?

## `temperature.linear_gradient`

Run 1: 10 agree, 0 disagree (`temperature.linear_gradient/run_1.py`)

Stated wrongly, the author thinks:

- the docstring says ModelChain uses this function when `temperature_model` is 'temperature_gradient', I would expect 'linear_gradient', because that is the function's name and the other value may not select it.

Run 2: 10 agree, 0 disagree (`temperature.linear_gradient/run_2.py`)

Stated wrongly, the author thinks:

- the docstring says ModelChain uses this function when `temperature_model` is 'temperature_gradient', but I would expect 'linear_gradient', matching the function name and the option name I recall from windpowerlib's ModelChain.

Run 3: 10 agree, 0 disagree (`temperature.linear_gradient/run_3.py`)

Stated wrongly, the author thinks:

- the docstring says the function is used when `temperature_model` is 'temperature_gradient', but I would expect 'linear_gradient', because that matches the function name and, as I recall, the ModelChain option (not verified against the code).

## `tools.gauss_distribution`

Run 1: 11 agree, 0 disagree (`tools.gauss_distribution/run_1.py`)

Stated wrongly, the author thinks:

- Returns is described as "Wind speed at hub height" with a type depending on `wind_speed`, but I would expect the Gaussian density f(x) with a type depending on `function_variable`, since the equation computes no wind speed and there is no `wind_speed` parameter.
- `function_variable` is documented as float while the return type is pandas.Series or numpy.array, but I would expect the input and return types to correspond (float to float, array to array), since the equation is evaluated element by element.

Run 2: 17 agree, 0 disagree (`tools.gauss_distribution/run_2.py`)

Stated wrongly, the author thinks:

- the Returns section says "Wind speed at hub height. Data type depends on the type of `wind_speed`", I would expect Gauss density values typed according to `function_variable`, because the equation gives a density and there is no `wind_speed` parameter.
- `function_variable` is documented as float but the return type as pandas.Series or numpy.array, I would expect both to allow float or array-like, because the equation is element-wise and a float input should give a scalar.

Run 3: 19 agree, 0 disagree (`tools.gauss_distribution/run_3.py`)

Stated wrongly, the author thinks:

- Returns says "Wind speed at hub height", I would expect the Gaussian probability density (units of 1/x), because the documented equation computes a density and not a wind speed.
- Returns says the data type depends on the type of `wind_speed`, I would expect it to depend on `function_variable`, because the signature has no `wind_speed` parameter.
- `function_variable` is typed as float while Returns lists pandas.Series or numpy.array, I would expect float, array or Series for both, because the two type statements do not match.

## `tools.linear_interpolation_extrapolation`

Run 1: 13 agree, 0 disagree (`tools.linear_interpolation_extrapolation/run_1.py`)

Stated wrongly, the author thinks:

- "the two closest heights are used", I would expect the bracketing pair when one exists, because with heights 10, 80, 200 and target 100 the stated rule extrapolates from 10 and 80 although 80 and 200 enclose the target.
- the example takes `[0]` from a date-indexed Series, I would expect `.iloc[0]`, because positional lookup through `[]` is deprecated in pandas 2 and fails in pandas 3.
- the example uses `freq='H'`, I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2.
- the task says the documentation cites the source paper, I would expect a reference in the Notes, but only the equation is given.

Run 2: 16 agree, 0 disagree (`tools.linear_interpolation_extrapolation/run_2.py`)

Stated wrongly, the author thinks:

- the example reads the result with `[0]`, I would expect `.iloc[0]`, because the result of a time series input has a DatetimeIndex and positional `[]` access is deprecated in pandas 2 and fails in pandas 3.
- the example uses `freq='H'`, I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2 and rejected in pandas 3.

Run 3: 13 agree, 0 disagree (`tools.linear_interpolation_extrapolation/run_3.py`)

Stated wrongly, the author thinks:

- "the two closest heights are used" means heights 10, 80, 200 m with target 100 m extrapolate from 10 and 80 m, whereas I would expect interpolation between the bracketing 80 and 200 m, as the data there surround the target.
- the example takes the first value with `[0]` on a date-indexed Series, whereas I would expect `.iloc[0]`, because positional lookup through `[]` is deprecated in pandas 2 and removed in pandas 3.
- the example uses `freq='H'`, whereas I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2.
- the docstring containing `\frac` and `\cdot` is shown without an `r` prefix, whereas I would expect a raw string, because Python reads `\f` as a form feed and `\c` is an invalid escape.
- the documentation is said to cite the source paper, but the text given contains no citation, so I would expect a reference for the method.

Not settled:

- with heights 80, 90, 120 m and target 100 m, 80 and 120 m tie as second closest; which should be used?
- with more than two heights and a missing value at one of the closest, should the result be NaN or be computed from the next closest height?

## `wind_speed.hellman`

Run 1: 11 agree, 0 disagree (`wind_speed.hellman/run_1.py`)

Stated wrongly, the author thinks:

- alpha = 1/ln(hub_height/z0), where I would expect the height in this approximation to be a reference or mean height between h_data and h_hub (e.g. sqrt(h_data*h_hub)), because matching the logarithmic profile over that interval needs an intermediate height, so using hub height gives a smaller exponent when extrapolating upwards; check against the cited pages.
- the parameter text says alpha = 1/ln(hub_height/z0) if roughness_length is given and hellman_exponent is None, "otherwise 1/7", where I would expect 1/7 only when both are None, because read literally it replaces a user-supplied exponent with 1/7.
- the Notes require `obstacle_height` to share the unit of the other lengths, where I would expect no mention of it, because this function has no such parameter.

Run 2: 12 agree, 0 disagree (`wind_speed.hellman/run_2.py`)

Stated wrongly, the author thinks:

- "otherwise `hellman_exponent` = 1/7" covers every case except "roughness length given and exponent None", I would expect 1/7 only when both are None, because as written it would discard a user-supplied exponent.
- the Notes require `obstacle_height` to share the unit of the other heights, I would expect it not to be mentioned, because `hellman` has no such parameter.

Run 3: 13 agree, 0 disagree (`wind_speed.hellman/run_3.py`)

Stated wrongly, the author thinks:

- "otherwise `hellman_exponent` = 1/7" after "If given and `hellman_exponent` is None", expected 1/7 only when both are None, since as written a user-supplied exponent would be replaced by 1/7.
- alpha = 1/ln(h_hub/z_0), expected the logarithm to use a representative height of the layer such as sqrt(h_hub*h_data), since a power law fitted to the logarithmic profile between two heights depends on both; please check against the cited pages.
- the Notes require `obstacle_height` to share the unit of the other lengths, expected no mention of it, since this function has no such parameter.

## `wind_speed.logarithmic_profile`

Run 1: 9 agree, 0 disagree (`wind_speed.logarithmic_profile/run_1.py`)

Stated wrongly, the author thinks:

- "Set `obstacle_height` to zero for widespread obstacles", I would expect zero for widely scattered (sparse) obstacles, because the displacement height d = 0.7 * obstacle_height applies where obstacles are widespread and dense.

Run 2: 10 agree, 0 disagree (`wind_speed.logarithmic_profile/run_2.py`)

Stated wrongly, the author thinks:

- "Set `obstacle_height` to zero for widespread obstacles" is stated, I would expect zero for non-widespread (isolated or no) obstacles, because the offset d = 0.7 * obstacle_height exists to account for widespread obstacles.

Run 3: 10 agree, 0 disagree (`wind_speed.logarithmic_profile/run_3.py`)

Stated wrongly, the author thinks:

- "Set `obstacle_height` to zero for widespread obstacles" is stated, but I would expect zero when there are no widespread obstacles, because the offset d = 0.7 * obstacle_height exists to account for widespread, dense obstacles.
