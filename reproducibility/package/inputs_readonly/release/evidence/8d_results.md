# D3-A4 | Full-dimensional control

The independently seeded arms used identical fixed launch and absorbing cylinders from the early well geometry, with x_bif = -0.85 and -0.12 as the only change to the drift. Each arm completed all 64 batches of 16,384 starts. The frozen direct DMC queue took 392.485 seconds and returned 0. Every saved path was re-read and its outcome, channel, step count and file hash checked. No path reached the cap or went missing.

| Gate | B hits / launches | Positive / launches | Positive / B hits (95% exact interval) | Force evaluations |
|---|---:|---:|---:|---:|
| Early | 62 / 1,048,576 | 9 / 1,048,576 | 0.1452 [0.0686, 0.2578] | 441,990,583 |
| Late | 9 / 1,048,576 | 2 / 1,048,576 | 0.2222 [0.0281, 0.6001] | 496,973,718 |

The late-minus-early difference in total B hitting probability was -5.0545e-5 (Newcombe 95% interval -6.7696e-5 to -3.5420e-5). The positive-channel hitting probability difference was -6.6757e-6 (nominal interval -1.4529e-5 to -1.9319e-7). The conditional channel-share difference was +0.0771 (nominal interval -0.1153 to +0.4091). In this fixed-geometry discrete-time model the controlled change reduced total transition probability, and the conditional channel-share change remains imprecise. This design does not hold the total probability constant, estimate full-space commitment depth, or directly measure pathway loss in a branching sampler.

The two confirmed queues together used 2,345,825,641 force evaluations, counting one model drift evaluation per Euler step for either dimension. The E1/E3 queue accounts for 1,406,861,340 of these; the two 8D arms account for 938,964,301. Absolute runtime comparisons between 2D and 8D kernels require the different per-step work. The presentation should retain separate costs by model. All counts and intervals are available in release/results/e2_8d_summary.json with the underlying trajectory arrays in release/results/e2_8d.
