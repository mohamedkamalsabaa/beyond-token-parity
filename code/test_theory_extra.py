"""Exact, independent checks for manuscript propositions (synthetic only)."""
from itertools import permutations, product
from math import comb
import numpy as np
checks = 0
for n in range(1, 8):
    for s in range(n+1):
        # uniform subset enumeration, equivalent to prefix of a uniform permutation
        from itertools import combinations
        for k in range(n+1):
            subsets = list(combinations(range(n), k))
            z = sum(all(i>=s for i in a) for a in subsets)/len(subsets)
            exact = (comb(n-s,k) if k<=n-s else 0)/comb(n,k)
            assert abs(z-exact)<1e-12
            checks += 1
# For three strictly increasing utility curves on a finite grid, equal credits
# are uniquely feasible if no group can lose utility and the budget is fixed.
for b0 in range(1,7):
    feasible=[a for a in product(range(3*b0+1),repeat=3)
              if sum(a)<=3*b0 and all(b>=b0 for b in a)]
    assert feasible==[(b0,b0,b0)]
    checks+=1
# covariance representation of AUC
rng=np.random.default_rng(123)
for n in range(1,101):
    c=rng.integers(1,100,n); y=rng.integers(0,2,n)
    lhs=np.sum(y*(1-c/c.sum()))/(2*n)
    cov=np.mean((c-c.mean())*(y-y.mean()))
    rhs=(n-1)/(2*n)*y.mean()-cov/(2*n*c.mean())
    assert np.isclose(lhs,rhs)
    checks+=1
print(f'{checks} extra exact/synthetic theory checks passed')
