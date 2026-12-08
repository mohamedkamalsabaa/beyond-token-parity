# Finite-workload bounds and uncertainty-aware extension (working notes)

These statements are conditional on the offline prefix protocol. They are elementary bounds, not certified claims of mathematical priority. The code tests them on constructed data. Authors must compare the statements with existing renewal/reward, finite-population and stochastic-knapsack work before claiming novelty.

Let n be workload size, c_i>0 and y_i in {0,1}, s=sum y_i, and b>=0. Let k_minus be the largest k for which the sum of the k largest costs is <= b; let k_plus be the largest k for which the sum of the k smallest costs is <= b. Empty sum is zero. For any order, its affordable prefix K satisfies k_minus<=K<=k_plus. Since successes are nonnegative, the number of successes in the first k_minus tasks is at most the realized number, and that in the first k_plus tasks is at least the realized number. Under uniform permutations the expected number in a fixed prefix of length k is ks/n. Hence

    (s/n) k_minus/n <= U(b) <= (s/n) k_plus/n.

For the aggregate approximation A(b)=(s/n)*min(1,b/(n*mean(c))), its absolute error is bounded by max(|A-L|,|A-H|), where L,H are the preceding endpoints. The interval may be loose. Equal costs imply K=min(n,floor(b/c)); then U=(s/n)K/n exactly; the fractional approximation differs by less than (s/n)/n before saturation. At b>=sum c, all orders attain s/n. For random ordering, a fixed k prefix is a sample without replacement, so the probability that it contains zero successes is h(k)=binom(n-s,k)/binom(n,k), with impossible binomial coefficients zero. Because k_minus<=K<=k_plus, event inclusion gives

    h(k_plus) <= Pr(no success in affordable prefix) <= h(k_minus).

No independence of cost and success is needed. At equal costs the risk is exactly h(K). For heterogeneous costs an aggregate risk baseline interpolates h at floor and ceil of min(n,b/mean(c)); this is a heuristic, not an exact probability. The proposed replay provides the full distributional risk.

For b smaller than the sum of the two smallest costs (n>=2), at most one item can be attempted; U(b)=sum_i y_i 1(c_i<=b)/n^2, and zero-success risk is 1-n U(b). This is the low-budget identity already in v07.

At each grid budget, the MC utility can also be expressed as sum_i w_i(b)y_i, with w_i(b)=Pr_MC(i lies in affordable prefix)/n. For fixed costs and fixed orders, the weights do not depend on labels. This identity accelerates conditional global and within-cluster label permutation tests. Their interpretation requires exchangeability under the chosen null; they cannot identify a causal effect of tokenization.

## Uncertainty-aware policy

Fit curves using calibration only. For cluster-resampled calibration curve U*, calculate the .95 quantile of the max absolute difference from the fitted curve across all languages/grid points; define lower U=max(0,Uhat-q). Also compute paired differences D_l(b)=U_l(b)-U_l(b0) and a separate .95 quantile of their maximum absolute deviations, defining lower D=Dhat-qD and setting lower D_l(b0)=0 exactly. Optimize min lower U subject to the common credit constraint and mean lower D >= -0.01 mean lower U_l(b0). Equal credits are feasible. Break ties by fitted mean. This is an empirical conservative calibration policy, not a theorem of simultaneous 95% coverage or a guarantee on held-out tasks; the two bands do not automatically provide 95% joint coverage. Report test welfare, worst-group improvement, actual spend, losses, and risk. The nested refits re-fit the original constrained policy, not the new uncertainty-aware policy; fixed-policy test resampling assesses the latter conditionally on its calibration fit. At most one primary statistical family (worst-group replay-vs-aggregate over 15 runs) is designated; wider exploratory intervals with extreme tails are flagged as poorly resolved with 5,000 replicates.

## Interpretation boundaries

TyDiQA-GoldP native-language items are not parallel. Train/dev are used as calibration/evaluation, article-title or exact-context hash grouping; the held-out dev set is not the private official test set. Differences may reflect topic and difficulty. English is retained for the access audit, distinct from the official non-English macro F1 convention. Constrained XNLI chooses the highest-logit token among single-token realizations A/B/C (with or without initial space); exactly one generated token is charged, no EOS. It is a separate protocol, not a counterfactual re-score of free generation. SQuAD 1.1 EM/F1 follows official lowercasing, English article removal, ASCII punctuation removal and whitespace tokenization; these metrics themselves have multilingual limitations.
