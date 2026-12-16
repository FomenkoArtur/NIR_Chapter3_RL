# C1 H5 technical recovery run 5

**Status:** `FAIL`; this is train-only evidence and is not validation/independent-test acceptance.
**Parent H5 run 3:** `NOT EVALUATED / TECHNICAL FAILURE` before round-3 update summary; saved DAgger labels and round-2 checkpoint were continued without replaying rollout seeds.
**Run 5:** warm-started from saved DAgger round-2; fresh update seed `178000004`; updates `1000`.
**Gates:** overfit closure `-3.8886371815981366`; family closure `-4.393035849904934`; paired run-2-to-recovery IAE improvement LCB95 `66.47630653929724`; max S4 FA `0.06565126050420167`; divergence `False.
Validation, independent-test, control/final and N=300 remain sealed.

| Profile | Fixed IAE | Matched PID IAE | Run-2 BC IAE | Recovery IAE | S4 FA | Diverged |
|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 278.293323634673 | 193.9459213744933 | 745.8025360116926 | 606.2897682348225 | 0.05330882352941176 | False |
| 1 | 287.1884877961351 | 233.82771422272074 | 701.9692215769202 | 566.4630500627464 | 0.042804621848739496 | False |
| 2 | 296.64059102772944 | 227.73468919206175 | 591.9945836967288 | 550.2613931117837 | 0.05409663865546219 | False |
| 3 | 302.7181668283969 | 241.6719944156734 | 463.46989042155417 | 479.68846565806655 | 0.06565126050420167 | False |
| 4 | 291.8345413815367 | 230.59523859084828 | 652.222225427435 | 502.4545937995863 | 0.0430672268907563 | False |
| 5 | 288.85207356467623 | 218.72364648801653 | 766.4460890826039 | 742.5898577090644 | 0.023634453781512604 | False |
| 6 | 287.96762311446366 | 221.33846951179004 | 855.4451301728734 | 653.7467575500445 | 0.04805672268907563 | False |
| 7 | 281.9302522050823 | 217.8320286542306 | 845.4179286111346 | 541.1654488586303 | 0.01995798319327731 | False |
