"""Run the integrated numerical reproduction workflow without overwriting archived results."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def run(*args, env):
    print('RUN', *args, flush=True)
    subprocess.run([sys.executable, *map(str,args)], cwd=ROOT, env=env, check=True)

def integrity():
    n=0
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest, rel=line.split('  ',1)
        path=ROOT/rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise SystemExit(f'Hash mismatch or missing file: {rel}')
        n+=1
    print(f'PASS {n} release file hashes',flush=True)

def compare(new, old):
    import pandas as pd
    import numpy as np
    x=pd.read_csv(new,keep_default_na=False); y=pd.read_csv(old,keep_default_na=False)
    assert list(x.columns)==list(y.columns) and x.shape==y.shape, (new,x.shape,y.shape)
    for col in x.columns:
        if pd.api.types.is_numeric_dtype(x[col]) and pd.api.types.is_numeric_dtype(y[col]):
            np.testing.assert_allclose(x[col],y[col],atol=1e-9,rtol=0,err_msg=f'{new.name}:{col}')
        else:
            # Numeric columns containing missing fields can be parsed as strings.
            a=pd.to_numeric(x[col],errors='coerce'); b=pd.to_numeric(y[col],errors='coerce')
            if (a.notna() | x[col].eq('')).all() and (b.notna() | y[col].eq('')).all():
                np.testing.assert_allclose(a,b,atol=1e-9,rtol=0,equal_nan=True,err_msg=f'{new.name}:{col}')
            else: assert x[col].tolist()==y[col].tolist(),(new.name,col)
    print('PASS reproduced CSV',new.name,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--quick',action='store_true');p.add_argument('--out',type=Path,default=ROOT/'reproduced_v23');a=p.parse_args();out=a.out.resolve()
    for protected in ['results','extension','tables','figures','code','checks','runtime_patches','provenance']:
        if out.is_relative_to(ROOT/protected): p.error('Choose a separate output directory, not an archived source directory.')
    if out==ROOT: p.error('Choose a separate output directory.')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONPATH=str(ROOT/'code'))
    integrity()
    for name in ['test_core','test_runner','test_full_audit','test_meter_audit','test_theory_extra','test_expansion']: run('code/'+name+'.py',env=env)
    for name in ['independent_math_checks','test_risk_extension','verify_v23_tables']: run('checks/'+name+'.py',env=env)
    if a.quick: print('PASS quick numerical checks');return
    out.mkdir(parents=True,exist_ok=True)
    run('checks/audit_numeric_stats.py','results','tables','--code','code','--out',out/'original_audit',env=env)
    run('checks/exact_telugu.py','results/scored_ledger.csv',env=env)
    run('checks/risk_baselines.py','results','--output',out/'risk_baselines.csv',env=env)
    compare(out/'risk_baselines.csv',ROOT/'results/risk_baselines.csv')
    run('checks/make_figures.py','results',out/'risk_baselines.csv',out/'figures',env=env)
    run('checks/paired_permutation.py','results','--code','code','--output',out/'paired_permutation.csv',env=env)
    run('checks/risk_extension.py','--out',out,'--bootstrap','250',env=env)
    run('checks/risk_reference_extension.py','--out',out,env=env)
    run('checks/verify_v23_tables.py','--extension',out,env=env)
    for name in ['policies.csv','allocations.csv','bootstrap.csv','risk_error_distribution.csv','reference_policies.csv','matched_constrained.csv','historical_tariff.csv']: compare(out/name,ROOT/'extension'/name)
    print('PASS full numerical reproduction workflow')

if __name__=='__main__': main()
