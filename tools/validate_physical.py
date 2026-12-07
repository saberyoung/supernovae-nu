#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import json
R=Path(__file__).resolve().parents[1];C=R/'results/physical';W=R/'work/physical_summary'
for name in ('energy_grid.csv','appendix_six_statistic_recovery.csv','appendix_spectral_timing_response.csv','appendix_null_crosscheck.csv','response_correlations.csv','response_groups.csv'):
    a=pd.read_csv(C/name);b=pd.read_csv(W/name)
    keys={'energy_grid.csv':['scale'],'appendix_six_statistic_recovery.csv':['arm','method'],'appendix_spectral_timing_response.csv':['model'],'appendix_null_crosscheck.csv':['method'],'response_correlations.csv':['variable','axis'],'response_groups.csv':['group']}[name]
    a=a.sort_values(keys).reset_index(drop=True);b=b.sort_values(keys).reset_index(drop=True)
    assert a[keys].equals(b[keys]),name
    for k in a.columns:
        if k not in b:raise ValueError(f'Missing {name}:{k}')
        if pd.api.types.is_numeric_dtype(a[k]):np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-11,equal_nan=True,err_msg=f'{name}:{k}')
        else:assert a[k].equals(b[k]),(name,k)
x=json.load(open(W/'response_decomposition.json'));assert np.isclose(x['total_response_ratio'],14.66509591988906)
print('Validation passed: physical power, grid inversion, response and null calibration.')
