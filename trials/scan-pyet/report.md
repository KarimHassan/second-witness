# Scan of pyet

21 functions, 3 runs each, tests by claude-sonnet-5-6.

Every line is a question for a person, not a verdict: the code, the test or the
documentation may be wrong. Read first what comes back in every run. Remarks that
seem to make the same point are shown once, in the words of the first run; the
saved test files hold all of them. Agreement does not show that a function is
correct.

| Function | Runs that disagree | Suspicions in every run | In some runs |
|---|---|---|---|
| `radiation.fao_24` | 3 of 3 | 4 | 1 |
| `combination.kimberly_penman` | 3 of 3 | 3 | 3 |
| `combination.pm` | 3 of 3 | 3 | 2 |
| `radiation.oudin` | 3 of 3 | 3 | 0 |
| `temperature.hamon` | 3 of 3 | 3 | 0 |
| `combination.thom_oliver` | 3 of 3 | 2 | 2 |
| `temperature.linacre` | 3 of 3 | 2 | 2 |
| `combination.penman` | 3 of 3 | 2 | 1 |
| `temperature.romanenko` | 3 of 3 | 2 | 0 |
| `temperature.blaney_criddle` | 3 of 3 | 1 | 1 |
| `radiation.hargreaves` | 3 of 3 | 1 | 0 |
| `combination.pm_fao56` | 2 of 3 | 3 | 1 |
| `radiation.turc` | 2 of 3 | 1 | 0 |
| `temperature.haude` | 1 of 3 | 1 | 4 |
| `combination.pm_asce` | 0 of 3 | 3 | 3 |
| `radiation.jensen_haise` | 0 of 3 | 3 | 0 |
| `combination.priestley_taylor` | 0 of 3 | 2 | 0 |
| `radiation.makkink` | 0 of 3 | 2 | 0 |
| `radiation.mcguinness_bordne` | 0 of 3 | 1 | 1 |
| `radiation.abtew` | 0 of 3 | 1 | 0 |
| `meteo_utils.calc_rho` | 0 of 3 | 0 | 4 |

## `radiation.fao_24`

Tests disagree in 3 of 3 runs:

```text
run 1: test_documented_equation_typical_day
    assert np.float64(4.064555810927882) == 7.7542 ± 0.0155084

run 1: test_documented_equation_second_day
    assert np.float64(5.4119341520848625) == 27.137 ± 0.054274

run 1: test_dry_calm_day_uses_intercept_of_w
    Exception: The maximum value of relative humidity provided is smaller than 1 [%], which is not realistic. Please convert the relative humidity to [%].

run 1: test_albedo_argument
    assert np.float64(5.36825429990634) == 10.096 ± 0.020192

run 1: test_negative_values_kept_without_clipping
    assert np.float64(-0.3) == -0.08587 ± 1.7e-04

run 1: test_pressure_from_elevation
    assert np.float64(4.214652826953925) == 8.021 ± 0.016042

run 1: test_series_is_computed_elementwise_and_keeps_index
    [0]: 4.064555810927882 (ACTUAL), 7.7542 (DESIRED)
    [1]: 5.4119341520848625 (ACTUAL), 27.137 (DESIRED)
    ACTUAL: array([4.064556, 5.411934])

run 2: test_humid_windy_case
    assert np.float64(3.5540577265054747) == 3.465634 ± 0.0173282

run 2: test_series_is_computed_elementwise_and_keeps_index
    [1]: 3.5540577265054747 (ACTUAL), 3.465634 (DESIRED)
    ACTUAL: array([3.940149, 3.554058, 5.249121])
    DESIRED: array([3.937249, 3.465634, 5.257677])

run 3: test_documented_equation_moderate_humidity
    assert np.float64(3.940148741112063) == 8.24004 ± 0.0412002

run 3: test_documented_equation_dry_air
    assert np.float64(3.029472888439756) == 17.25739 ± 0.086287

run 3: test_albedo_argument_is_applied
    assert np.float64(5.206686676768912) == 10.72628 ± 0.0536314

run 3: test_pressure_from_elevation
    assert np.float64(4.095535629926147) == 8.542 ± 0.04271

run 3: test_negative_value_is_kept_without_clipping
    assert np.float64(-0.3) == -0.08343 ± 4.2e-04

run 3: test_series_is_evaluated_elementwise_and_keeps_index
    [0]: 3.940148741112063 (ACTUAL), 8.24004 (DESIRED)
    [1]: 3.029472888439756 (ACTUAL), 17.25739 (DESIRED)
    ACTUAL: array([3.940149, 3.029473, 0.      ])
```

Stated wrongly, the author thinks:

- **3 of 3** w has -3.15*(rh/100)^2, I would expect -0.315*(rh/100)^2, because Jensen et al. (1990) give -0.315e-4*RH^2 with RH in percent.
- **3 of 3** w ends in -0.0011*u_2, I would expect -0.0011*u_2^2, because the cited polynomial has a quadratic wind term.
- **3 of 3** PE = (-0.3*Delta + Rs*(1-albedo)*w)/(lambda*(Delta+gamma)), I would expect -0.3 + w*Delta/(Delta+gamma)*Rs/lambda, because Delta weights the radiation term and the -0.3 mm/d intercept stands alone.
- **3 of 3** Rs is multiplied by (1-albedo), I would expect incoming Rs without it, because the FAO-24 radiation method is calibrated on solar radiation rather than net shortwave radiation.
- **1 of 3** wind is described as "mean day wind speed", I would expect mean daytime wind speed at 2 m, because FAO-24 defines the wind term of this correction using daytime wind.

Not settled:

- **2 of 3** lambda, gamma and Delta are not defined in the documentation; should lambda be fixed at 2.45 MJ/kg or vary with temperature, and which formulas give gamma and Delta?
- **2 of 3** pressure and elevation are both optional; which one takes precedence when both are given?
- **1 of 3** "mean day wind speed" could mean the 24-hour mean or the daytime mean (FAO-24 uses daytime wind), so which should the caller supply?

## `combination.kimberly_penman`

Tests disagree in 3 of 3 runs:

```text
run 1: test_full_equation_day_173
    assert 4.464191504270491 == 4.40241 ± 0.022012

run 1: test_seasonal_wind_function[2019-06-22-0.224465]
    assert 0.2926698562964655 == 0.224465 ± 0.00112232

run 1: test_seasonal_wind_function[2019-08-31-0.220794]
    assert 0.3358244273516433 == 0.220794 ± 0.00110397

run 1: test_seasonal_wind_function[2019-01-15-0.170926]
    assert 0.24440440405530853 == 0.170926 ± 8.5e-04

run 1: test_stronger_wind
    assert 0.731674640741164 == 0.421509 ± 0.00210755

run 1: test_soil_heat_flux_is_subtracted
    assert 3.0736842882791486 == 3.00976 ± 0.0150488

run 1: test_es_is_mean_of_tmax_and_tmin_saturation_pressures
    assert 0.336881907391254 == 0.258376 ± 0.00129188

run 1: test_ea_from_rhmax_and_rhmin
    assert 0.3644152233649575 == 0.279492 ± 0.00139746

run 1: test_ea_from_mean_relative_humidity
    assert 0.2917438362023835 == 0.223756 ± 0.00111878

run 1: test_pressure_from_elevation
    assert 0.26962524876893784 == 0.206789 ± 0.00103395

run 1: test_negative_values_kept_without_clipping
    assert -1.097837359694876 == -1.16818 ± 0.0058409

run 2: test_documented_wind_function_on_day_173
    assert np.float64(3.0929356707037496) == 3.0199 ± 0.0150995

run 2: test_documented_wind_function_on_day_243
    assert np.float64(3.138928884457789) == 3.016 ± 0.01508

run 2: test_documented_wind_function_in_calm_air
    assert np.float64(2.7810144319826833) == 2.8801 ± 0.0144005

run 3: test_value_on_day_173
    assert np.float64(3.7796099563781222) == 3.698245 ± 0.00739649

run 3: test_value_on_day_243
    assert np.float64(3.8308322668498644) == 3.693893 ± 0.00738779

run 3: test_value_on_day_1
    assert np.float64(3.7222049655138973) == 3.634767 ± 0.00726953

run 3: test_zero_wind_keeps_the_wind_independent_term
    assert np.float64(3.432225522275654) == 3.542565 ± 0.00708513

run 3: test_higher_wind_speed
    assert np.float64(4.300686607531825) == 3.931766 ± 0.00786353

run 3: test_soil_heat_flux_is_subtracted_from_net_radiation
    assert np.float64(3.2075723693321803) == 3.126207 ± 0.00625241

run 3: test_each_date_uses_its_own_day_of_year_and_index_is_kept
    [0]: 3.7222049655138973 (ACTUAL), 3.634767 (DESIRED)
    [1]: 3.7796099563781222 (ACTUAL), 3.698245 (DESIRED)
    [2]: 3.8308322668498644 (ACTUAL), 3.693893 (DESIRED)
```

Stated wrongly, the author thinks:

- **3 of 3** w = u2*(0.4+0.14*exp(..173..)) + (0.605+0.345*exp(..243..)); I expect w = (0.4+..173..) + (0.605+..243..)*u2, because in Wright's wind function the second coefficient multiplies wind speed.
- **3 of 3** the aerodynamic term is gamma*(es-ea)*w; I expect gamma*6.43*(es-ea)*w with energy in MJ m-2 d-1 and vapour pressure in kPa, otherwise that term is too small by that factor.
- **3 of 3** the Notes say "Following oudin_which_2005" while the summary cites Wright (1982); I expect Wright as the equation's source, because Oudin et al. (2005) is a study of PET inputs for rainfall-runoff models, not the origin of the Kimberly-Penman equation.
- **2 of 3** the day-173 amplitude is 0.14; I would expect 1.4, as in aw = 0.4 + 1.4*exp(-((J-173)/58)^2).
- **2 of 3** kab is given the unit [degrees]; I would expect a dimensionless coefficient, since it is derived from as1 and bs1 to estimate clear-sky radiation.
- **1 of 3** the first seasonal amplitude is 0.14; I expect 1.4, as in Wright (1982) as tabulated by Jensen et al. (1990).

Not settled:

- **2 of 3** the seasonal terms peak at fixed northern-hemisphere days (173, 243); should J be shifted for southern-hemisphere sites (lat < 0), or used as is?
- **2 of 3** when tmax and tmin are supplied, is es the saturation pressure at tmean or the average of those at tmax and tmin?
- **1 of 3** is lambda fixed at 2.45 MJ kg-1 or calculated from tmean?

## `combination.pm`

Tests disagree in 3 of 3 runs:

```text
run 1: test_zero_surface_resistance
    [0]: 4.941554420760176 (ACTUAL), 5.99033 (DESIRED)
    [1]: 4.941554420760176 (ACTUAL), 5.99033 (DESIRED)
    [2]: 4.941554420760176 (ACTUAL), 5.99033 (DESIRED)

run 1: test_lai_eff_method_2_below_cap
run 2: test_lai_eff_method_2_below_cap
run 3: test_lai_eff_method_2_below_cap
    AttributeError: 'float' object has no attribute 'copy'

run 2: test_aerodynamic_resistance_method_1
    [0]: 6.024329128761179 (ACTUAL), 5.252 (DESIRED)
    [1]: 6.024329128761179 (ACTUAL), 5.252 (DESIRED)
    [2]: 6.024329128761179 (ACTUAL), 5.252 (DESIRED)
```

Stated wrongly, the author thinks:

- **3 of 3** a_s and a_sh are documented inputs and Schymanski (2017) is cited, but the equation uses neither; I would expect gamma to be scaled by a_sh/a_s, or the parameters to be described as unused.
- **3 of 3** a_sh is described with "(2)" while its default is 1; I would expect the text and default to agree or the meaning of 2 to be explained.
- **3 of 3** kab is given in [degrees]; I would expect a dimensionless coefficient, since it is derived from as1 and bs1 to estimate clear-sky radiation.
- **1 of 3** the example pm(tmean, wind, rn=rn, rh=rh) gives neither pressure nor elevation; I would expect one of them, since gamma and air density depend on pressure and no default is documented.
- **1 of 3** tmean is typed as float or xarray.DataArray only, I would expect pandas.Series to be listed too, because the other daily inputs and the return value allow it.

Not settled:

- **3 of 3** for lai_eff=2 and LAI > 4, "(LAI>4=4)" can mean LAI is capped at 4 (LAI_eff = 2) or LAI_eff is 4; which is intended?
- **3 of 3** when both lai and r_s are omitted, the source of LAI is not stated; is it derived from croph (and by which formula, e.g. 24*croph) or something else?

## `radiation.oudin`

Tests disagree in 3 of 3 runs:

```text
run 1: test_clip_zero_false_keeps_negative_value
    assert 0.0 == -0.6571 ± 0.026284

run 2: test_clip_zero_false_keeps_negative_values
    assert np.float64(0.0) <= (np.float64(-0.6376033501236374) * 0.998)

run 3: test_clip_zero_false_keeps_negative_value
    assert np.float64(0.0) == -0.8286 ± 0.029001
```

Stated wrongly, the author thinks:

- **3 of 3** Notes say "else: PET = 0" unconditionally, but I would expect this only when clip_zero=True, because clip_zero=False implies negative values are returned.
- **3 of 3** Notes hard-code 5 and 100 in the equation and condition, but I would expect k2 and k1 (PET = Ra*(T+k2)/(lambda*k1) if T+k2 > 0), because both are adjustable parameters.
- **3 of 3** The clip_zero parameter is described again under Returns, but I would expect only the return value there, because clip_zero is an input.

Not settled:

- **3 of 3** The value of lambda is not stated; should it be a constant 2.45 MJ kg-1 or vary with tmean?

## `temperature.hamon`

Tests disagree in 3 of 3 runs:

```text
run 1: test_method2_warm_values_at_equator
    [0]: 1.4190430946639965 (ACTUAL), 1.55076 (DESIRED)
    [1]: 2.4188829122845554 (ACTUAL), 2.852272 (DESIRED)
    ACTUAL: array([1.419043, 2.418883])

run 2: test_method0_equator_values
run 2: test_method0_is_default
run 2: test_method0_calibration_coefficient
and 9 more tests with the same message
    TypeError: assert_allclose() got an unexpected keyword argument 'rel'

run 3: test_method2_equator_values
    [1]: 1.4190430946639965 (ACTUAL), 1.55076 (DESIRED)
    [2]: 2.4188829122845554 (ACTUAL), 2.852272 (DESIRED)
    ACTUAL: array([0.799587, 1.419043, 2.418883])
```

Stated wrongly, the author thinks:

- **3 of 3** method 1 states pt = 4.95 exp(0.062 T)/16, I would expect /100, because Hamon's formula with c = 13.97 uses /100 and /16 gives about 14.9 mm/d at 20 °C and 12 h.
- **3 of 3** method 2 states exp(17.27 T/(T + 273.3)), I would expect exp(17.27 T/(T + 237.3)), because this is the Tetens saturation vapour pressure term.
- **3 of 3** n is described as actual sunshine duration, I would expect possible daylight hours for method 3, because Hamon's D is day length and not measured sunshine.

Not settled:

- **2 of 3** method 3 does not define es or the default for n; should es come from tmean or from tmax and tmin, and is n = None replaced by the computed day length?
- **2 of 3** DL has no stated formula; which day-length definition (for example FAO-56 equation 34) should be used away from the equator?
- **2 of 3** e_s is undefined for method 3; when tmax and tmin are given, should it come from tmean or be the average of e_s(tmax) and e_s(tmin)?

## `combination.thom_oliver`

Tests disagree in 3 of 3 runs:

```text
run 1: test_radiation_term_only
    assert np.float64(2.2944285263595074) == 2.781012 ± 0.0139051

run 1: test_soil_heat_flux_is_subtracted
    assert np.float64(1.8355428210876061) == 2.224809 ± 0.011124

run 1: test_aerodynamic_term_only
    assert np.float64(1.4382010424580058) == 1.743205 ± 0.00871603

run 1: test_both_terms_are_added
    assert np.float64(3.7326295688175133) == 4.524217 ± 0.0226211

run 1: test_custom_wind_coefficients
    assert np.float64(0.6816352874539264) == 0.970749 ± 0.00485374

run 1: test_mean_relative_humidity_gives_vapour_pressure_deficit
    assert np.float64(1.681459280703942) == 2.038053 ± 0.0101903

run 1: test_pressure_is_derived_from_elevation
    assert np.float64(1.3434667999843308) == 1.605946 ± 0.00802973

run 1: test_negative_values_are_kept_without_clipping
    assert np.float64(-1...2142631797537) == -1.390506 ± 0.00695253

run 1: test_daily_series_is_evaluated_elementwise_and_keeps_index
    [0]: 2.2944285263595074 (ACTUAL), 2.781012 (DESIRED)
    [1]: 1.4382010424580058 (ACTUAL), 1.743205 (DESIRED)
    [2]: 1.1472142631797537 (ACTUAL), 1.390506 (DESIRED)

run 2: test_zero_surface_resistance
    assert 3.7232392429848726 == 4.52109 ± 0.0135633

run 3: test_zero_surface_resistance
    [0]: 4.789718191480025 (ACTUAL), 5.8161 (DESIRED)
    [1]: 4.789718191480025 (ACTUAL), 5.8161 (DESIRED)
    [2]: 4.789718191480025 (ACTUAL), 5.8161 (DESIRED)

run 3: test_surface_resistance_from_lai_method_2_below_cap
    AttributeError: 'int' object has no attribute 'copy'
```

Stated wrongly, the author thinks:

- **3 of 3** the Notes give w = 2.6(1+0.53u2), but the signature default is bw=0.536; one of the two should be corrected so the documented and default results agree.
- **3 of 3** ra_method defaults to 0, but only methods 1 and 2 are documented, so the default aerodynamic resistance is undefined in the documentation.
- **2 of 3** the equation divides 2.5*gamma*(es-ea)*w by lambda, but I would expect only the radiation term to be divided by lambda, because w = 2.6*(1+0.536*u2) with a deficit in kPa is a Penman wind function already in mm/d (the aerodynamic tests here follow the equation as written, so passing them does not show that it is physically right).
- **1 of 3** kab is given in [degrees]; I would expect it to be dimensionless, since it is a coefficient derived from as1 and bs1 for scaling radiation.

Not settled:

- **2 of 3** it is unstated whether the srs CO2 correction also applies to a user-supplied r_s or only to r_l; which is intended when co2 differs from 300 ppm?
- **1 of 3** which r_a applies with the default ra_method=0 when r_s is above zero; should it be 208/u2, the FAO-1990 equation 36 value, or something else?
- **1 of 3** which surface resistance applies when both r_s and lai are omitted; should it come from r_l and croph (and by which LAI relation), or be a fixed value?
- **1 of 3** es with tmax and tmin supplied could be e0(tmean) or the mean of e0(tmax) and e0(tmin); which is intended?
- **1 of 3** lai_eff=2 says "(LAI>4=4)"; for LAI above 4, is LAI capped at 4 before halving (LAI_eff=2), or is LAI_eff itself set to 4?

## `temperature.linacre`

Tests disagree in 3 of 3 runs:

```text
run 1: test_linacre_matches_equation[20.0-100.0-50.0-10.0-5.933333333333334]
run 1: test_linacre_matches_equation[10.0-1000.0-60.0-5.0-3.9285714285714284]
run 1: test_linacre_matches_equation[30.0-500.0-20.0-18.0-7.725]
and 18 more tests with the same message
    Exception: Latitude must be provided in radians! Use pyet.deg_to_rad()to convert from degrees to radians.
```

Stated wrongly, the author thinks:

- **3 of 3** the equation defines no T_m and never uses elevation, I would expect "T_m = T_a + 0.006 h" to be stated, because elevation is a required argument and Linacre's method depends on it.
- **3 of 3** lat is documented as "optional", I would expect it to be required, because the signature gives it no default and the equation needs it.
- **2 of 3** the equation uses signed `lat` in (100 - lat), but I would expect the absolute latitude, because otherwise mirror-image southern and northern sites with identical weather get different PET.
- **1 of 3** the example `linacre(tmean, elevation, lat)` passes no tdew, tmax or tmin, but the equation needs T_d; I would expect the example to pass a humidity input or the docstring to say how T_d is estimated.

Not settled:

- **3 of 3** the example omits tdew, tmax and tmin, so how is T_d obtained when tdew is not given, and which inputs are then required or take precedence?
- **1 of 3** the sign of lat for southern-hemisphere sites is not stated, so should a negative latitude enter (100 - lat) as given or as its absolute value?

## `combination.penman`

Tests disagree in 3 of 3 runs:

```text
run 1: test_base_case
run 1: test_soil_heat_flux_is_subtracted
run 1: test_zero_wind_keeps_aw_term
and 6 more tests with the same message
    TypeError: assert_allclose() got an unexpected keyword argument 'rel'

run 2: test_aerodynamic_term_only
    [0]: 0.6587004428794658 (ACTUAL), 1.72611 (DESIRED)
    [1]: 0.6587004428794658 (ACTUAL), 1.72611 (DESIRED)
    [2]: 0.6587004428794658 (ACTUAL), 1.72611 (DESIRED)

run 2: test_radiation_and_aerodynamic_terms_add
run 2: test_soil_heat_flux_is_subtracted_from_net_radiation
    [0]: 3.4397148748621493 (ACTUAL), 4.50712 (DESIRED)
    [1]: 3.4397148748621493 (ACTUAL), 4.50712 (DESIRED)
    [2]: 3.4397148748621493 (ACTUAL), 4.50712 (DESIRED)

run 2: test_calm_conditions_keep_aw_part_of_wind_function
    [0]: 0.31759905635461233 (ACTUAL), 0.83226 (DESIRED)
    [1]: 0.31759905635461233 (ACTUAL), 0.83226 (DESIRED)
    [2]: 0.31759905635461233 (ACTUAL), 0.83226 (DESIRED)

run 2: test_custom_wind_coefficients
    [0]: 0.6351981127092247 (ACTUAL), 1.66452 (DESIRED)
    [1]: 0.6351981127092247 (ACTUAL), 1.66452 (DESIRED)
    [2]: 0.6351981127092247 (ACTUAL), 1.66452 (DESIRED)

run 2: test_mean_relative_humidity_gives_vapour_pressure_deficit
    [0]: 3.5511307581706735 (ACTUAL), 4.79908 (DESIRED)
    [1]: 3.5511307581706735 (ACTUAL), 4.79908 (DESIRED)
    [2]: 3.5511307581706735 (ACTUAL), 4.79908 (DESIRED)

run 2: test_net_radiation_computed_from_solar_radiation
    [0]: 2.682837890996997 (ACTUAL), 3.75024 (DESIRED)
    [1]: 2.682837890996997 (ACTUAL), 3.75024 (DESIRED)
    [2]: 2.682837890996997 (ACTUAL), 3.75024 (DESIRED)

run 3: test_combined_radiation_and_aerodynamic_terms
run 3: test_sea_level_elevation_matches_standard_pressure
    assert array([3.5511..., 3.55113076]) == approx([4.806... ± 0.0240324])

run 3: test_calm_conditions_keep_aw_part_of_wind_function
    assert array([3.1523..., 3.15233378]) == approx([3.759... ± 0.0187991])

run 3: test_custom_wind_coefficients
    assert array([4.0806..., 4.08063215]) == approx([6.196... ± 0.0309808])

run 3: test_actual_vapour_pressure_given_directly
    assert array([3.6625..., 3.66254419]) == approx([5.098... ± 0.0254944])

run 3: test_vapour_pressures_from_temperature_and_humidity_extremes
    assert array([3.5193..., 3.51933339]) == approx([4.723... ± 0.0236151])

run 3: test_net_radiation_estimated_from_solar_radiation
    assert array([2.8215..., 2.82156752]) == approx([4.361... ± 0.0218085])
```

Stated wrongly, the author thinks:

- **3 of 3** the documented equation has gamma*(aw+bw*u2)*(es-ea) with no conversion factor; I would expect 6.43*(aw+bw*u2)*(es-ea)/lambda (about 2.6 times larger), as in Penman and Valiantzas, and the tests use that form.
- **3 of 3** kab is given in [degrees]; I would expect it to be dimensionless [-], because it is described as a coefficient derived from the radiation fractions as1 and bs1.
- **1 of 3** the default albedo is 0.23, a reference grass value; Penman's open-water wind function (aw=1) would normally go with a water albedo of about 0.05 to 0.08.

Not settled:

- **2 of 3** es when tmax and tmin are given; should it be es(tmean) or the mean of es(tmax) and es(tmin)?
- **1 of 3** the latent heat of vaporization; should lambda be fixed at 2.45 MJ/kg or vary with tmean?

## `temperature.romanenko`

Tests disagree in 3 of 3 runs:

```text
run 1: test_series_default_k[0.0-0.0-4.5]
run 2: test_series_default_k[0.0-0.0-4.5]
run 3: test_series_values_with_default_k[0.0-0.0-4.5]
    Exception: The maximum value of relative humidity provided is smaller than 1 [%], which is not realistic. Please convert the relative humidity to [%].

run 1: test_float_inputs
run 3: test_float_input
    AttributeError: 'numpy.float64' object has no attribute 'where'
```

Stated wrongly, the author thinks:

- **3 of 3** the equation is written k(1 + (T/25)^2 (1 - ea/es), with an unclosed parenthesis; I would expect k(1 + T/25)^2 (1 - ea/es), because Romanenko's term is (25 + T)^2 and the other reading, k(1 + (T/25)^2), gives different values.
- **3 of 3** the default k=4.5 is given for output in mm/d; I would expect about 3.7, because the monthly form 0.0018(25 + T)^2(100 - RH) equals 112.5(1 + T/25)^2(1 - RH/100) mm/month, so check k against the cited source.

Not settled:

- **3 of 3** how ea and es are formed from tmax, tmin, rhmax and rhmin, and their priority over rh, is unstated; should they follow FAO-56 (saturation pressures at tmax and tmin), and which humidity input wins?

## `temperature.blaney_criddle`

Tests disagree in 3 of 3 runs:

```text
run 1: test_method0_default_coefficients
    [0]: 2.107024 (ACTUAL), 2.11624 (DESIRED)
    [1]: 3.423184 (ACTUAL), 3.44104 (DESIRED)
    [2]: 4.739344 (ACTUAL), 4.76584 (DESIRED)

run 1: test_method0_custom_coefficients
    [0]: 11.3608 (ACTUAL), 11.398 (DESIRED)
    ACTUAL: array([11.3608])
    DESIRED: array([11.398])

run 1: test_method2_moderate_conditions
    [0]: 2.181837585576674 (ACTUAL), 4.820517113 (DESIRED)
    ACTUAL: array([2.181838])
    DESIRED: array([4.820517])

run 1: test_method2_dry_windy_series_inputs
    [0]: 6.436483278301944 (ACTUAL), 8.39506766 (DESIRED)
    ACTUAL: array([6.436483])
    DESIRED: array([8.395068])

run 1: test_clip_zero_methods_0_and_1[0--1.85816]
run 3: test_negative_values_clipped_only_when_requested[0--1.85816]
    [0]: -1.8414560000000002 (ACTUAL), -1.85816 (DESIRED)
    ACTUAL: array([-1.841456])
    DESIRED: array([-1.85816])

run 1: test_clip_zero_method2
    [0]: -0.015683431141110038 (ACTUAL), -0.54325014 (DESIRED)
    ACTUAL: array([-0.015683])
    DESIRED: array([-0.54325])

run 1: test_computed_py_at_equator_full_year
run 1: test_computed_py_uses_entire_year_for_short_series
    [0]: 3.077732240437159 (ACTUAL), 3.0861643835616435 (DESIRED)
    [1]: 3.077732240437159 (ACTUAL), 3.0861643835616435 (DESIRED)
    [2]: 3.077732240437159 (ACTUAL), 3.0861643835616435 (DESIRED)

run 1: test_computed_py_sums_to_100_percent_over_year
    assert np.float64(99.80520167003806) == 100.0 ± 1.0e-04

run 2: test_method_0_default_coefficients
    [0]: 0.5567776 (ACTUAL), 0.557296 (DESIRED)
    [1]: 1.7413216000000002 (ACTUAL), 1.749616 (DESIRED)
    [2]: 2.9258656000000007 (ACTUAL), 2.941936 (DESIRED)

run 2: test_method_0_custom_coefficients
    [0]: 3.128596000000001 (ACTUAL), 3.14701 (DESIRED)
    ACTUAL: array([3.128596])
    DESIRED: array([3.14701])

run 2: test_method_0_clips_negative_values_by_default
    [1]: 2.9258656000000007 (ACTUAL), 2.941936 (DESIRED)
    ACTUAL: array([0.      , 2.925866])
    DESIRED: array([0.      , 2.941936])

run 2: test_method_0_keeps_negative_values_without_clipping
    [0]: -0.6277664000000001 (ACTUAL), -0.635024 (DESIRED)
    ACTUAL: array([-0.627766])
    DESIRED: array([-0.635024])

run 2: test_method_2_moderate_conditions
    [0]: 2.181837585576674 (ACTUAL), 4.147998735 (DESIRED)
    ACTUAL: array([2.181838])
    DESIRED: array([4.147999])

run 2: test_method_2_series_inputs
    [0]: 2.181837585576674 (ACTUAL), 4.147998735 (DESIRED)
    [1]: 0.0 (ACTUAL), 1.592143738 (DESIRED)
    ACTUAL: array([2.181838, 0.      ])

run 2: test_method_2_clip_zero
    [0]: -1.081482449510983 (ACTUAL), -0.63105515 (DESIRED)
    ACTUAL: array([-1.081482])
    DESIRED: array([-0.631055])

run 2: test_default_py_at_equator[0-3.008027397]
    [0]: 2.979311475409837 (ACTUAL), 3.008027397 (DESIRED)
    [1]: 2.979311475409837 (ACTUAL), 3.008027397 (DESIRED)
    [2]: 2.979311475409837 (ACTUAL), 3.008027397 (DESIRED)

run 2: test_default_py_at_equator[1-3.086164384]
    [0]: 3.077732240437159 (ACTUAL), 3.086164384 (DESIRED)
    [1]: 3.077732240437159 (ACTUAL), 3.086164384 (DESIRED)
    [2]: 3.077732240437159 (ACTUAL), 3.086164384 (DESIRED)

run 2: test_default_py_sums_to_100_percent_over_a_year
    assert np.float64(99.80520167003806) == 100.0 ± 0.1

run 3: test_method_0_default_coefficients
    [0]: 0.7908639999999998 (ACTUAL), 0.79144 (DESIRED)
    [1]: 3.423184 (ACTUAL), 3.44104 (DESIRED)
    [2]: 4.739344 (ACTUAL), 4.76584 (DESIRED)

run 3: test_method_0_custom_coefficients
    [0]: 3.1803999999999997 (ACTUAL), 3.199 (DESIRED)
    ACTUAL: array([3.1804])
    DESIRED: array([3.199])

run 3: test_method_2_scalar_auxiliary_inputs
    [0]: 2.182392471868951 (ACTUAL), 4.820517 (DESIRED)
    ACTUAL: array([2.182392])
    DESIRED: array([4.820517])

run 3: test_method_2_series_auxiliary_inputs
    [0]: 2.182392471868951 (ACTUAL), 4.820517 (DESIRED)
    [1]: 0.5262371999594406 (ACTUAL), 3.637819 (DESIRED)
    ACTUAL: array([2.182392, 0.526237])

run 3: test_computed_py_at_equator_uses_entire_year
    [0]: 3.077732240437159 (ACTUAL), 3.0861644 (DESIRED)
    [1]: 3.077732240437159 (ACTUAL), 3.0861644 (DESIRED)
    [2]: 3.077732240437159 (ACTUAL), 3.0861644 (DESIRED)

run 3: test_computed_py_sums_to_100_percent_over_a_year
    assert np.float64(1124.408351357524) == 1126.45 ± 0.00112645
```

Stated wrongly, the author thinks:

- **3 of 3** lat is documented as "optional", but the signature makes it a required positional argument.
- **1 of 3** method 2 is attributed to McMahon et al. (2013) but has no elevation term, whereas I recall their FAO-24 procedure also applying a factor (1 + 0.1*elevation/1000), so high-altitude sites may be underestimated.

Not settled:

- **2 of 3** for computed py in a leap year, is the annual daylight total taken over the 366-day calendar year or a standard 365-day year?
- **1 of 3** nn is optional and method 2 needs n/N; should an omitted nn be computed from lat and date, and with which daylight-hour formula?
- **1 of 3** wind is called "mean day wind speed" while the equation uses u_2; should method 2 receive the daytime or the 24-hour mean wind speed at 2 m?

## `radiation.hargreaves`

Tests disagree in 3 of 3 runs:

```text
run 1: test_method_0_documented_equation[26.6-17.6-20.972]
    assert np.float64(3.5723474056455364) == 20.972 ± 0.10486

run 1: test_method_0_documented_equation[30.0-14.0-27.963]
    assert np.float64(4.76312987419405) == 27.963 ± 0.139815

run 1: test_custom_k
    assert np.float64(0.6086221505914619) == 3.573 ± 0.017865

run 1: test_method_1_to_method_0_ratio_is_chs_for_each_day
    [0]: 1.5184565217391304 (ACTUAL), 0.2587 (DESIRED)
    [1]: 0.8751521739130439 (ACTUAL), 0.1491 (DESIRED)
    [2]: 1.6217608695652177 (ACTUAL), 0.2763 (DESIRED)

run 2: test_default_arguments_follow_documented_equation
    assert np.float64(3.6071059390137483) == 21.1915 ± 0.105958

run 2: test_method_0_with_custom_k
    assert np.float64(0.6145439747949349) == 3.6104 ± 0.018052

run 2: test_method_1_to_method_0_ratio_is_chs[22.0-18.0-0.2587]
    assert np.float64(1.5184565217391304) == 0.2587 ± 2.6e-09

run 2: test_method_1_to_method_0_ratio_is_chs[25.0-15.0-0.1543]
    assert np.float64(0.9056739130434782) == 0.1543 ± 1.5e-09

run 2: test_method_1_to_method_0_ratio_is_chs[28.0-12.0-0.1831]
    assert np.float64(1.0747173913043482) == 0.1831 ± 1.8e-09

run 3: test_method0_matches_equation_with_explicit_k
run 3: test_series_index_is_preserved_and_days_are_independent
    assert np.float64(0.672829760238442) == 3.9554 ± 0.019777

run 3: test_negative_values_are_kept_without_clipping
    assert np.float64(-0...0811092963102) == -0.2302 ± 0.01151
```

Stated wrongly, the author thinks:

- **3 of 3** method 0 is documented as k*Ra*(Tmean+17.8)*sqrt(TD)/lambda with k=0.0135, but I would expect a radiation coefficient of about 0.17 as well (overall about 0.0023), because 0.0135 converts solar radiation, not Ra*sqrt(TD), so the stated form gives about 21 mm/d in the example tested above (the method 0 tests only confirm the documented form, not that it is physically right).

Not settled:

- **3 of 3** latent heat of vaporization: should lambda be a constant 2.45 MJ kg-1 or depend on tmean (e.g. 2.501 - 0.002361*tmean)?

## `combination.pm_fao56`

Tests disagree in 2 of 3 runs:

```text
run 2: test_ea_from_rhmax_only
run 3: test_rhmax_only
    TypeError: unsupported operand type(s) for *: 'float' and 'NoneType'
```

Stated wrongly, the author thinks:

- **3 of 3** the example `pm_fao56(tmean, wind, rn=rn, rh=rh)` gives no pressure or elevation, I would expect one of them, because gamma in the equation depends on atmospheric pressure.
- **3 of 3** `kab` is given in [degrees], I would expect dimensionless [-], because a coefficient derived from as1 and bs1 for clear-sky radiation is a fraction of extraterrestrial radiation.
- **3 of 3** the result is called "potential evapotranspiration", I would expect "reference evapotranspiration (ET0)", because FAO-56 defines this equation for a hypothetical grass reference surface.
- **1 of 3** `wind` is described as "mean day wind speed [m/s]", I would expect "at 2 m height", because the equation uses u2 and FAO-56 requires wind at (or converted to) 2 m.

Not settled:

- **2 of 3** when rs is given with tmean but without tmax and tmin, should net long-wave radiation be computed from tmean, or should the call be rejected?
- **1 of 3** several humidity inputs can be supplied together (ea, rhmax/rhmin, rh), so which one takes precedence?
- **1 of 3** both `pressure` and `elevation` can be supplied and may disagree; which one takes precedence for the psychrometric constant and, separately, for clear-sky radiation?

## `radiation.turc`

Tests disagree in 2 of 3 runs:

```text
run 1: test_zero_relative_humidity
    Exception: The maximum value of relative humidity provided is smaller than 1 [%], which is not realistic. Please convert the relative humidity to [%].

run 1: test_zero_temperature_gives_zero
    ACTUAL: array([nan,  0.])
    DESIRED: array([0., 0.])

run 2: test_zero_temperature_gives_zero
    ACTUAL: array([nan])
    DESIRED: array([0.])
```

Stated wrongly, the author thinks:

- **3 of 3** the Notes equations write PET = k(...)(23.88Rs+50)0.013 with default k=0.013, expected 0.013 (= k) only once, because McMahon S9.10/S9.11 apply it once and applying it twice makes PET about 77 times too small.

Not settled:

- **1 of 3** below -15 °C the ratio T/(T+15) turns positive, so clip_zero does not remove the resulting PET; should such cold days return the raw equation value, zero, or missing?

## `temperature.haude`

Tests disagree in 1 of 3 runs:

```text
run 1: test_growing_season_monthly_values[2001-04-15-3.3905]
run 1: test_growing_season_monthly_values[2001-05-15-3.3905]
run 1: test_k_scales_result[1.0]
    assert np.float64(4.55964847830852) == 3.3905 ± 0.0169525

run 1: test_growing_season_monthly_values[2001-06-15-3.2736]
    assert np.float64(4.325820351215775) == 3.2736 ± 0.016368

run 1: test_growing_season_monthly_values[2001-07-15-3.0398]
    assert np.float64(4.091992224123031) == 3.0398 ± 0.015199

run 1: test_growing_season_monthly_values[2001-08-15-2.9229]
    assert np.float64(3.858164097030286) == 2.9229 ± 0.0146145

run 1: test_growing_season_monthly_values[2001-09-15-2.689]
    assert np.float64(3.6243359699375417) == 2.689 ± 0.013445

run 1: test_several_temperatures_and_humidities
    [0]: 1.4367162646270726 (ACTUAL), 1.0683 (DESIRED)
    [1]: 4.55964847830852 (ACTUAL), 3.3905 (DESIRED)
    [2]: 9.92877223749609 (ACTUAL), 7.3829 (DESIRED)

run 1: test_factor_follows_each_date_across_month_boundary
    [0]: 4.325820351215775 (ACTUAL), 3.2736 (DESIRED)
    [1]: 4.091992224123031 (ACTUAL), 3.0398 (DESIRED)
    ACTUAL: array([4.32582 , 4.091992])

run 1: test_float_rh_applies_to_all_days
    [0]: 2.8734325292541456 (ACTUAL), 2.1367 (DESIRED)
    [1]: 9.92877223749609 (ACTUAL), 7.3829 (DESIRED)
    ACTUAL: array([2.873433, 9.928772])

run 1: test_k_scales_result[0.5]
    assert np.float64(2.27982423915426) == 1.69525 ± 0.00847625

run 1: test_k_scales_result[1.7]
    assert np.float64(7.7514024131244845) == 5.76385 ± 0.0288192

run 1: test_clip_zero_default_replaces_negative_values
    [1]: 4.55964847830852 (ACTUAL), 3.3905 (DESIRED)
    ACTUAL: array([0.      , 4.559648])
    DESIRED: array([0.    , 3.3905])

run 1: test_clip_zero_false_keeps_negative_values
    assert np.float64(-0...9296956617042) == -0.6781 ± 0.0033905
```

Stated wrongly, the author thinks:

- **3 of 3** the argument is named tmean but is described as the 2pm or maximum temperature, so I would expect a different name or an explicit warning, because users may pass the daily mean and underestimate PET.
- **2 of 3** e_s and e_a have no stated unit or formula, whereas I would expect hPa for Haude factors, because using kPa would make PET ten times too small.
- **1 of 3** the equation uses f without defining it, and I would expect its values, its dependence on month and its vegetation type to be documented, because they directly set the result.
- **1 of 3** the equation PET = k * f * (e_s - e_a) never defines f, I would expect its values, units and source table, because the absolute result cannot be verified without them.
- **1 of 3** tmean is "temperature at 2pm or maximum daily temperature", I would expect the 2pm temperature or a stated approximation, because Haude pairs it with 2pm humidity and the daily maximum can raise the deficit.

Not settled:

- **2 of 3** published Haude factor tables differ by vegetation and source, especially outside April to September, so which table and which October to March values should this function use?
- **1 of 3** the equation uses `f` without defining it, so absolute PET values are untested here; which Haude factors should apply (monthly values, source table and land cover)?

## `combination.pm_asce`

Stated wrongly, the author thinks:

- **3 of 3** the Notes give the resistance form of Penman-Monteith (r_a, r_s, K_min, lambda), I would expect the ASCE standardized equation with 0.408, Cn, Cd and u2, because the parameters cn and cd do not appear in the stated equation.
- **3 of 3** defaults are cn=900 and cd=0.34 even with etype="rs", I would expect 1600 and 0.38 for daily alfalfa reference, so the function must override the defaults or "rs" gives a result that mixes the two surfaces.
- **3 of 3** kab is given in "degrees", I would expect a dimensionless coefficient, because a clear-sky radiation coefficient derived from as1 and bs1 is a fraction of extraterrestrial radiation.
- **2 of 3** the summary says "potential evapotranspiration" according to Monteith (1965), I would expect "reference evapotranspiration" according to ASCE-EWRI (2005), because the standardized method applies to defined grass or alfalfa surfaces.
- **2 of 3** the example is pm_asce(tmean, wind, rn=rn, rh=rh), I would expect pressure or elevation to be passed as well, because the psychrometric constant cannot be computed without one of them.
- **1 of 3** bs1 is an "empirical coefficient for extraterrestrial radiation"; I would expect it to be described through as1+bs1, the fraction of extraterrestrial radiation reaching the earth on clear days (n = N).

Not settled:

- **3 of 3** wind has no stated measurement height; must the caller supply wind speed at 2 m, as the ASCE equation requires?
- **2 of 3** with rh and also tmax and tmin, is ea equal to rh/100*e0(tmean) (ASCE) or rh/100*(e0(tmax)+e0(tmin))/2 (FAO-56 equation 19)?
- **1 of 3** cn and cd can be passed together with etype='rs'; should the explicit values or the etype values take precedence?

## `radiation.jensen_haise`

Stated wrongly, the author thinks:

- **3 of 3** method 1 is Ra*(T+5)/(68*lambda) attributed to Oudin (2005), I would expect Ra*(T+5)/(100*lambda), because Oudin proposed 100 and the divisor 68 belongs to the McGuinness-Bordne formula.
- **3 of 3** the example is jensen_haise(tmean, lat), I would expect jensen_haise(tmean, rs) or jensen_haise(tmean, lat=lat, method=1), because the second positional argument is rs.
- **3 of 3** cr is given as dimensionless [-], I would expect [°C-1], because cr*(Tmean-Tx) must be dimensionless for Rs/lambda to give mm d-1.

Not settled:

- **3 of 3** lambda is not defined in the documentation, so should it be the constant 2.45 MJ kg-1 or a temperature-dependent value such as 2.501 - 0.002361*tmean?

## `combination.priestley_taylor`

Stated wrongly, the author thinks:

- **3 of 3** the example `priestley_taylor(tmean, rn=rn, rh=rh)` gives neither pressure nor elevation, I would expect one of them, because gamma in the stated equation depends on atmospheric pressure and rh is not needed when rn is given.
- **3 of 3** `kab` is documented in [degrees], I would expect it to be dimensionless [-], because a coefficient derived from as1 and bs1 for clear-sky radiation is not an angle.

Not settled:

- **3 of 3** latent heat of vaporization, should lambda be the FAO-56 constant 2.45 MJ/kg or vary with temperature (for example 2.501 - 0.002361*tmean)?
- **1 of 3** actual vapour pressure from mean rh, should it be rh times the average of es(tmax) and es(tmin), or rh times es(tmean)?
- **1 of 3** clear-sky radiation when rso and kab are omitted and elevation is above zero; should Rso be (0.75 + 2e-5 * elevation) * Ra or (as1 + bs1) * Ra?

## `radiation.makkink`

Stated wrongly, the author thinks:

- **3 of 3** the method is cited to Makkink (1957) with 0.65 and no intercept, I would expect 0.61*Delta/(Delta+gamma)*Rs/lambda - 0.12 for that source, because the 0.65 form is the later KNMI/de Bruin variant.
- **3 of 3** the equation hard-codes 0.65, I would expect k in its place, because k is a documented calibration coefficient with 0.65 only as its default.

Not settled:

- **3 of 3** lambda is not defined; should it be the constant 2.45 MJ/kg or depend on temperature (2.501 - 0.002361*T)?
- **3 of 3** pressure and elevation are both optional with no stated rule; which takes precedence if both are given, and what is assumed if neither is?

## `radiation.mcguinness_bordne`

Stated wrongly, the author thinks:

- **3 of 3** `lat` is documented as "optional", but the signature gives it no default; I would expect it to be documented as required, since Ra depends on latitude.
- **1 of 3** `k` is given as dimensionless [-], but I would expect [°C-1], since Ra/lambda is already in mm d-1 and k multiplies (Tmean + 5) in °C.

Not settled:

- **3 of 3** the latent heat of vaporization is not defined; should lambda be a constant 2.45 MJ kg-1 or vary with tmean (for example 2.501 - 0.002361 * tmean)?

## `radiation.abtew`

Stated wrongly, the author thinks:

- **3 of 3** the docstring with `\frac` and `\lambda` is shown without an r prefix, I would expect a raw string, because `\f` is otherwise read as a form feed and corrupts the equation.

Not settled:

- **1 of 3** lambda is not defined in the documentation; should it follow 2.501 - 0.002361*tmean (assumed by these tests, since tmean has no other role in the equation) or another formulation?
- **1 of 3** lambda is not defined in the documentation; should it be computed from tmean (as these tests assume, using FAO-56 Eq. 3-1) or fixed at 2.45 MJ kg-1, and which formula is intended?

## `meteo_utils.calc_rho`

Stated wrongly, the author thinks:

- **1 of 3** the constant is stated as 3.486, but I would expect about 3.484 from equation 3-5, rho = P / (T_KV * R), because 1 / 0.287 = 3.4843 (FAO-56 itself prints 3.486, so the tests use it).
- **1 of 3** the Notes give rho = 3.486 P / T_KV without defining T_KV or showing ea, I would expect T_KV = (T + 273.16) / (1 - 0.378 ea / P) to be stated, because otherwise the role of the ea argument is undocumented.
- **1 of 3** the constant is given as 3.486, I would expect about 3.484 from 1000 / 287.058 (specific gas constant of dry air in J/kg/K), although 3.486 is what the cited source prints.
- **1 of 3** the docstring is shown without an r prefix but contains \frac, I would expect a raw string, because Python reads \f as a form feed and corrupts the equation.

Not settled:

- **1 of 3** the docstring does not define T_KV or its Kelvin offset; should T_K be T + 273.15 or FAO-56's T + 273.16? (These tests accept either.)
