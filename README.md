# Multi-Verse Optimizer on CEC2017

Does a more elaborate algorithm search better? This project implements the Multi-Verse Optimizer (MVO) in C++, a population-based metaheuristic by Mirjalili, Mirjalili and Hatamlou (2016), adds two variants and compares the three on the 30 functions of the CEC2017 benchmark.

## The algorithms

- `mvo.cc`: the baseline. Universes are candidate solutions; white and black holes exchange variables between them, and wormholes move them around the best one.
- `mvo_memetic.cc`: symmetric wormholes plus a Solis-Wets local search when the search stalls near the end.
- `mvo_restart.cc`: CHC-style restarts when the population loses its diversity.

In this implementation the roulette that picks white holes favours universes with a higher error. That keeps the population diverse, and the wormholes provide the pull towards good solutions.

## Results

![Mean rank of the three versions](images/comparison.webp)

Mean rank over the 30 functions, from 1 (always the best) to 3 (always the worst):

| Dimensions | Baseline | Memetic | Restart |
|---|---|---|---|
| 10 | 2.07 | 2.03 | **1.90** |
| 30 | **1.70** | 2.27 | 2.03 |
| 50 | **1.77** | 2.40 | 1.83 |

Neither variant shows a clear improvement on the baseline. The memetic one ranks worse in 30 and 50 dimensions (Wilcoxon signed-rank test, p = 0.04 in both, uncorrected), and restarting makes no measurable difference in any.

## Build and run

The benchmark is not included. It comes from Daniel Molina's [cec2017real](https://github.com/dmolina/cec2017real).

```sh
git clone https://github.com/dmolina/cec2017real
cmake -S . -B build && cmake --build build
ln -s cec2017real/code/input_data input_data
mkdir -p results_mvo results_mvo_memetic results_mvo_restart
./build/mvo 10            # dimensions to run; all three if omitted
./build/mvo_memetic 10
./build/mvo_restart 10
python analyze.py         # needs pandas and scipy, and results for all three
```

Every configuration runs 10 times with seeds 42 to 51 and a budget of 10,000 x D evaluations. The logs append to existing files, so empty the results folders before repeating an experiment.

`results.csv` holds the mean error and standard deviation of each algorithm on every function and dimension.

## Credits

CEC2017 benchmark code and the original Solis-Wets example: Daniel Molina.

More details at [jugabe.dev](https://jugabe.dev/projects/multi-verse-optimizer/).
