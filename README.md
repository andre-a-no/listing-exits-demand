# Identifying Demand and the Value of Waiting from Listing Exits

All observations are synthetic. The scripts use Python 3.12 and packages in requirements.txt. Run without -O and from a fresh copy. No network access is needed after installation.

    python -m pip install -r requirements.txt
    python verify.py

The verification script reproduces the six-cycle example, tests shifted designs, recreates all 45 point-estimation and 36 confidence-procedure rows in a temporary directory, and compares them with the archived numerical results. The 36 rows use the two bands on the same samples. In all there are 450,000 point-estimation samples and 36,000 separate samples in the confidence-region experiment.

## Individual programs

- solve_graph.py uses exact rational triples, a spanning tree and a polynomial greatest common divisor to check admissible roots. It tests a tree, a degenerate cycle and incompatible data. It requires exact inputs.
- decision_pair.py verifies the six-cycle example, including an independent integral check and an illustrative numerical maximum over [60,250]. The analytical proof covers all positive prices.
- experiment.py contains the model, rectangular and extra-price inversions. shifted.py implements the two-date shift method and checks exact examples including the endpoints.
- budget.py regenerates results/budget.csv. For each row the generator uses seed sequence [24122601, total budget, regime index, design index]. Each scenario has 10,000 independent draws. The joint success percentage includes all draws, and conditional medians use only locally valid estimates.
- regions.py regenerates results/regions.csv. The seed is 2026122407. Counts for H and CP are paired within each design and scenario. The outer projection covers the full range of the bounded shape coordinate in 500 closed bins. Each row has 2,000 draws. A width is the median span of the hull among nonempty sets. A retained shape means its bin is retained. The unresolved count is conservative. Neither retention nor an unresolved comparison guarantees an exact feasible solution.
- In both tables G is log change. The slope column gives the change in withdrawal rate per price step. The three designs are fixed12, shifted12 and extra13. The stress test with positive slope deliberately violates the fitted model.

Files in results are saved outputs. Running a program directly overwrites its own table. Tiny floating-point differences may occur with different numerical libraries.

## Additional results in the Econometric Theory version

- added_checks.py checks both six-cycle polynomials and the inequalities at their roots using exact arithmetic. It checks the crossing of the two payoffs when prices straddle the withdrawal payoff, solves the binary minimax problem numerically and checks multiplicities 1 to 5. The deterministic design stress test uses seed 20261224. It also reconstructs all twelve common-grid rates at three different shapes on a flat market and checks the withdrawal sensitivity threshold. Additional tests cover the inversion guard and a configurable reference coordinate in regions.py.
- direct.py produces the six rows of results/direct.csv (Table 4) using two independent binomial counts. It sums in both orders. The output columns contain probabilities, and the manuscript reports percentages. A probability rounded to 1 in the CSV is subject to floating-point precision. The decision at 100 is compared with 82.5. The other price is 125 or 156.25 in that cell. The two 12-group designs use the same pair. The simultaneous interval rule uses the same marginal endpoints as Table 3. The targeted rule requires a pair chosen before observing the counts. It is not a simultaneous guarantee after selecting a pair.
- The example assumes constant withdrawal across prices. The direct bound needs the withdrawal intensity at 100 to be at most the total exit rate at the other price. Conclusions concern the specified seller, payoff parameters, time horizon and designs. Neither the decision frequency nor its statistical confidence level is an estimate of real-world sale probability.

Table 1 uses decision.csv, Table 2 uses budget.csv, Table 3 uses regions.csv and Table 4 uses direct.csv. All four files are recreated by verify.py under a temporary directory, leaving the released files unchanged.
