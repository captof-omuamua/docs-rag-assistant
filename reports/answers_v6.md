Search-per-figure (plan+retry) runs. Dev was used to choose; test was run once.

| Run | n | Correct | Wrong | Refused | p50 s | p95 s |
|---|---|---|---|---|---|---|
| dev_v6_plan | 48 | 54.2% | 35.4% | 10.4% | 4.1 | 6.5 |
| dev_v6_plan-retry | 48 | 58.3% | 31.2% | 10.4% | 4.1 | 8.2 |
| dev_v6_plan-retry_unans | 48 | 0.0% | 2.1% | 97.9% | 5.3 | 11.8 |
| dev_v6_single | 48 | 45.8% | 29.2% | 25.0% | 2.6 | 4.9 |
| test_v6_plan-retry | 102 | 61.8% | 28.4% | 9.8% | 3.8 | 7.0 |
| test_v6_plan-retry_single | 102 | 66.7% | 24.5% | 8.8% | 4.0 | 6.9 |
| test_v6_plan-retry_unans | 102 | 0.0% | 2.0% | 98.0% | 4.7 | 11.7 |
