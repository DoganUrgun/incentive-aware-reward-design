# Reported results

FC is Forced Coordination, AA is Asymmetric Advantages and LBF is Level-Based Foraging. B and 2B denote 409,600 and 819,200 training transitions.

| Reference | Data |
|---|---|
| Table 2 | [Returns, completion rates and individual search means](performance.csv) |
| Tables 3, A1 and A2 | [Differences and 95% bootstrap intervals](comparisons.csv) |
| Table 5 | [Credit allocation by policy seed](credit_allocation.csv) |
| Figure 3 | [Learning curves, final returns, recipe events and plotting code](figure3/) |
| Appendix A.1 | [Initial searches](appendix/initial_searches.csv) and [manual controls](appendix/manual_controls.csv) |
| Appendix A.2 | [Compute and estimated cost by search](search_compute.csv) |

Filter `performance.csv` by `table` to select Table 2 or the unadjusted AA rewards (`A2`). In `comparisons.csv`, each difference is the method mean minus the reference mean. The `A2` rows compare the two agents. The `additional` rows give the AA and LBF comparisons with the Eureka pattern.

The compute records cover 27 initial searches and six searches with extended reports. The AA totals include interrupted confirmations. The fixed AA adjustments used 50 additional policy runs outside search, totaling 40,960,000 transitions.
