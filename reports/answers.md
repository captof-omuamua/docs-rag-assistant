Gate-1 threshold chosen on dev: 0.998

| split | setting | gate | n | correct_% | incorrect_% | refused_% | judge_used | llm_p50_s | llm_p95_s | cost_usd |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | All 84 filings in one index | no gate 1 | 48 | 47.9 | 27.1 | 25.0 | 26 | 1.39 | 3.34 | 0.0 |
| dev | All 84 filings in one index | gate 1 at 0.998 | 48 | 27.1 | 4.2 | 68.8 | 26 | 1.39 | 3.34 | 0.0 |
| dev | Question's own filing only | no gate 1 | 48 | 47.9 | 25.0 | 27.1 | 26 | 1.48 | 3.54 | 0.0 |
| dev | Question's own filing only | gate 1 at 0.998 | 48 | 25.0 | 4.2 | 70.8 | 26 | 1.48 | 3.54 | 0.0 |
| dev | Company's filings hidden (should refuse) | no gate 1 | 48 | 0.0 | 4.2 | 95.8 | 0 | 0.63 | 1.21 | 0.0 |
| dev | Company's filings hidden (should refuse) | gate 1 at 0.998 | 48 | 0.0 | 2.1 | 97.9 | 0 | 0.63 | 1.21 | 0.0 |
| test | All 84 filings in one index | no gate 1 | 102 | 54.9 | 27.5 | 17.6 | 64 | 1.42 | 4.04 | 0.0 |
| test | All 84 filings in one index | gate 1 at 0.998 | 102 | 15.7 | 4.9 | 79.4 | 64 | 1.42 | 4.04 | 0.0 |
| test | Question's own filing only | no gate 1 | 102 | 54.9 | 28.4 | 16.7 | 65 | 1.48 | 3.69 | 0.0 |
| test | Question's own filing only | gate 1 at 0.998 | 102 | 14.7 | 3.9 | 81.4 | 65 | 1.48 | 3.69 | 0.0 |
| test | Company's filings hidden (should refuse) | no gate 1 | 102 | 0.0 | 2.0 | 98.0 | 0 | 0.64 | 1.03 | 0.0 |
| test | Company's filings hidden (should refuse) | gate 1 at 0.998 | 102 | 0.0 | 0.0 | 100.0 | 0 | 0.64 | 1.03 | 0.0 |
