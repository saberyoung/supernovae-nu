#!/usr/bin/env python3
from pathlib import Path
import subprocess,sys,os
ROOT=Path(__file__).resolve().parent
steps=[['tools/validate.py'],['analysis/optical_diagnostics.py','--root','.'],['analysis/physical_results.py'],['tools/validate_physical.py'],['figures/make_all.py']]
for step in steps:
    print('[reproduce]',' '.join(step),flush=True)
    subprocess.run([sys.executable,*step],cwd=ROOT,check=True,env={**os.environ,'MPLBACKEND':'Agg'})
print('Reproduction complete. Figures are in figures/output/.')
