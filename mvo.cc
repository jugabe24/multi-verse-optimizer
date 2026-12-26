// Baseline Multi-Verse Optimizer (MVO) on the CEC2017 benchmark.
extern "C" {
#include "cec17.h"
}
#include <cstdlib>
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <cmath>

using namespace std;


void clip(vector<double> &sol, double lower, double upper) {
  for (auto &val : sol) {
    if (val < lower) val = lower;
    else if (val > upper) val = upper;
  }
}

// Roulette-wheel selection over the cumulative normalised inflation rates.
// Returns the chosen index (r is uniform in [0,1)).
int roulette_wheel(const vector<double> &cumprob, double r) {
  for (unsigned i = 0; i < cumprob.size(); i++) {
    if (r <= cumprob[i]) return i;
  }
  return cumprob.size() - 1;
}

// Multi-Verse Optimizer (MVO)
//   - White/black holes: universes exchange variables according to their
//     inflation rate (normalised fitness). -> EXPLORATION
//   - Wormholes: variables travel around the best universe, controlled by WEP
//     (probability) and TDR (distance). -> EXPLOITATION
template <class Random>
double mvo(int dim, int maxevals, double lower, double upper, Random &random) {
  const int N = 50;                 // number of universes (population)
  const double WEP_min = 0.2;       // minimum Wormhole Existence Probability
  const double WEP_max = 1.0;       // maximum WEP
  const double p = 6.0;             // exploitation exponent for TDR

  std::uniform_real_distribution<double> dis(lower, upper);
  std::uniform_real_distribution<double> unif(0.0, 1.0);

  // Random initial universes
  vector<vector<double>> universes(N, vector<double>(dim));
  vector<double> inflation(N);      // fitness of each universe
  for (int i = 0; i < N; i++) {
    for (int d = 0; d < dim; d++) universes[i][d] = dis(random);
  }

  // Initial evaluation
  int evals = 0;
  vector<double> best_universe(dim);
  double best_inflation = -1;
  for (int i = 0; i < N; i++) {
    inflation[i] = cec17_fitness(&universes[i][0]);
    evals++;
    if (best_inflation < 0 || inflation[i] < best_inflation) {
      best_inflation = inflation[i];
      best_universe = universes[i];
    }
  }

  // Expected number of iterations, used to scale WEP and TDR
  int max_iter = maxevals / N;
  int iter = 0;

  while (evals < maxevals) {
    iter++;

    // WEP grows linearly: more exploitation as the search advances
    double WEP = WEP_min + (double)iter / max_iter * (WEP_max - WEP_min);
    // TDR shrinks: steps around the best universe get finer
    double TDR = 1.0 - pow((double)iter / max_iter, 1.0 / p);

    // Sort universes by inflation (lower fitness = better universe)
    vector<int> idx(N);
    iota(idx.begin(), idx.end(), 0);
    sort(idx.begin(), idx.end(), [&](int a, int b) {
      return inflation[a] < inflation[b];
    });

    // Sorted universes and their fitness
    vector<vector<double>> sorted_u(N);
    vector<double> sorted_inf(N);
    for (int i = 0; i < N; i++) {
      sorted_u[i] = universes[idx[i]];
      sorted_inf[i] = inflation[idx[i]];
    }

    // Normalise inflation to [0,1] for the roulette. A higher value means a
    // higher error, so in this variant white holes are drawn mostly from the
    // worse universes, which favours diversity; the pull towards good solutions
    // comes from the wormholes.
    double mn = *min_element(sorted_inf.begin(), sorted_inf.end());
    double mx = *max_element(sorted_inf.begin(), sorted_inf.end());
    vector<double> norm(N);
    double sum = 0.0;
    for (int i = 0; i < N; i++) {
      norm[i] = (mx > mn) ? (sorted_inf[i] - mn) / (mx - mn) : 0.0;
      sum += norm[i];
    }
    // Cumulative probability for the roulette
    vector<double> cumprob(N);
    double acc = 0.0;
    for (int i = 0; i < N; i++) {
      acc += (sum > 0) ? norm[i] / sum : 1.0 / N;
      cumprob[i] = acc;
    }

    // The best solution found so far is kept apart in best_universe
    for (int i = 0; i < N && evals < maxevals; i++) {
      vector<double> newsol = sorted_u[i];

      for (int d = 0; d < dim; d++) {
        double r1 = unif(random);
        // White/black hole: take the variable from a universe drawn by roulette
        if (r1 < norm[i]) {
          int white = roulette_wheel(cumprob, unif(random));
          newsol[d] = sorted_u[white][d];
        }
        // Wormhole: travel around the best universe
        double r2 = unif(random);
        if (r2 < WEP) {
          double r3 = unif(random);
          double r4 = unif(random);
          double range = upper - lower;
          if (r3 < 0.5) {
            newsol[d] = best_universe[d] + TDR * (range * r4 + lower);
          } else {
            newsol[d] = best_universe[d] - TDR * (range * r4 + lower);
          }
        }
      }

      clip(newsol, lower, upper);
      double newfit = cec17_fitness(&newsol[0]);
      evals++;

      sorted_u[i] = newsol;
      sorted_inf[i] = newfit;

      if (newfit < best_inflation) {
        best_inflation = newfit;
        best_universe = newsol;
      }
    }

    // Copy the population back
    universes = sorted_u;
    inflation = sorted_inf;
  }

  return best_inflation;
}

int main(int argc, char *argv[]) {
  // Usage: ./mvo [dimension ...]   (default: 10 30 50)
  vector<int> dims;
  for (int i = 1; i < argc; i++) dims.push_back(atoi(argv[i]));
  if (dims.empty()) dims = {10, 30, 50};

  const int RUNS = 10;       // independent runs per function
  const int SEED = 42;

  for (int dim : dims) {
    for (int funcid = 1; funcid <= 30; funcid++) {
      double total = 0;
      for (int run = 0; run < RUNS; run++) {
        // Initialise on every run: the logger counts evaluations from here, so
        // each run gets its own set of milestones in results_mvo/.
        cec17_init("mvo", funcid, dim);
        std::mt19937 gen(SEED + run);
        total += cec17_error(mvo(dim, 10000 * dim, -100.0, 100.0, gen));
      }
      cout << "mvo D" << dim << " F" << funcid << ": mean error "
           << scientific << total / RUNS << endl;
    }
  }
  return 0;
}
