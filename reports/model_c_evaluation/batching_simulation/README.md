# Batching waste simulation — completed 2026-11-27

Using all 213,156 test examples, the fixed B+C blend reduced allocated output-token slots by **18.98%** versus FIFO in the primary static-batching scenario. Sorting by input length saved 8.52%; Model B saved 17.41%. The blend therefore provides a useful signal in this simulated workload, although this is not evidence of a measured GPU speedup.

## Protocol fixed before the first run

- Separate queues for each of the 25 target model IDs; never batch requests for different LLMs together.
- Five seeded random queue orders: 11, 29, 47, 71, 97. These are synthetic queues; timestamps and conversational dependencies are not modeled.
- Reorder only within the same 256-request pool for every method.
- Static batch sizes 8, 16 and 32, with 32 designated as the primary scenario.
- FIFO preserves the randomized queue. Input-length ordering uses prompt plus history token count. Learned ordering uses `P(medium) + 2 * P(long)`. No parameters were fitted in this simulation.
- Oracle ordering uses actual response lengths as an unavailable-information reference.
- Batch allocation = batch size × longest actual response length in that batch. Wasted slots = allocation − sum of actual response lengths. Partial batches use their actual request count.
- All examples and raw response lengths are included in the primary run. Useful generated content is unchanged by ordering; the saved slots are padding in the simulation.

## Primary result: batch size 32

| Ordering | Mean allocated-slot saving vs FIFO | Range over five queue orders |
|---|---:|---:|
| Input length | 8.52% | 5.86–10.83% |
| Model B | 17.41% | 14.65–19.78% |
| Model C | 17.06% | 14.25–19.03% |
| B+C blend | **18.98%** | **16.20–21.42%** |
| Oracle length | 34.63% | 31.92–37.14% |

FIFO allocates about 236.57 million output-token slots; the blend allocates 191.68 million. The useful response-token total is 41.37 million for both. Wasted slots fall from 195.20 million to 150.32 million, a **23.00% reduction in padding waste**. The 18.98% total-allocation saving and 23.00% waste reduction have different denominators and must not be conflated. Blend allocation savings for batch sizes 8 and 16 are 21.27% and 21.04%.

## Tail audit and explicitly hypothetical sensitivity scenario

The length distribution has median 132, p99 671, p99.9 about 1,110, and maximum **738,447** tokens. There are 46 test rows above 8,192 tokens (about 0.022% of examples), accounting for 8.40% of raw response tokens. Their influence on max-based padding can be substantial. These labels require source-data investigation before claiming a realistic deployed workload; unusually large labels have not been declared invalid or deleted.

After observing this tail, a second scenario simulated an 8,192-token output cap while retaining every row and leaving all prediction scores and source labels unchanged. This is a post-audit sensitivity scenario, not a revised test set. At batch size 32, the blend saved **24.94%** of total allocated slots and reduced padding waste by **34.50%** versus FIFO. Input-length ordering saved 7.04% of total slots. Report both raw and capped results, including the fact that the cap scenario was added after inspecting the raw length distribution.

## Limits

This simulation does not model continuous batching, arrival times, waiting latency, prediction runtime, hardware memory allocation, or the cost of running both encoders. It uses the project's shared `cl100k_base` token counts, not each target LLM's native tokenizer. It therefore cannot establish net GPU speedup, cost savings, or serving feasibility. Five queue seeds describe sensitivity to queue order; their range is not a statistical confidence interval for deployment savings. The project test set had already been opened for evaluation; no model settings were fitted to the simulation outcome.

## Files and reproduction

- `batching_simulation.png` and `.pdf`: original-length scenario.
- `results.json`, `summary.csv`, `all_runs.csv`, `per_model_results.csv`: exact results, seeds and assumptions.
- `cap_8192/`: separately labeled output-cap scenario with the same artifacts.
- Run `python src/model_c/simulate_batching_waste.py` for the primary analysis.
- Run `python src/model_c/simulate_batching_waste.py --output-cap 8192` for the sensitivity scenario.

The script validates saved prediction/sample alignment, all-row coverage in every run and consistency of useful/allocated token totals. It does not require a GPU.
