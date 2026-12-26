// Memetic MVO: MVO + Solis-Wets local search.
// Two changes over the baseline:
//   (1) Symmetric wormhole operator: x_j = X_j ± TDR·(ub-lb)·r4, without the
//       "+ lb" term of the baseline.
//   (2) A conservative Solis-Wets local search on the best universe: only in the
//       final phase, only when the search has stalled, with a small budget and
//       accepting improvements only. The best universe survives every iteration.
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

int roulette_wheel(const vector<double> &cumprob, double r) {
  for (unsigned i = 0; i < cumprob.size(); i++)
    if (r <= cumprob[i]) return i;
  return cumprob.size() - 1;
}

// Solis-Wets local search, adapted from the example by D. Molina (cec2017real)
void increm_bias(vector<double> &bias, const vector<double> &dif) {
  for (unsigned i = 0; i < bias.size(); i++)
    bias[i] = 0.2 * bias[i] + 0.4 * (dif[i] + bias[i]);
}
void decrement_bias(vector<double> &bias, const vector<double> &dif) {
  for (unsigned i = 0; i < bias.size(); i++)
    bias[i] = bias[i] - 0.4 * (dif[i] + bias[i]);
}

template <class Random>
int soliswets(vector<double> &sol, double &fitness, double delta,
              int maxevals, double lower, double upper, Random &random) {
  const size_t dim = sol.size();
  vector<double> bias(dim, 0.0), dif(dim), newsol(dim);
  double newfit;
  int evals = 0, num_success = 0, num_failed = 0;
  while (evals < maxevals) {
    std::uniform_real_distribution<double> distribution(0.0, delta);
    for (size_t i = 0; i < dim; i++) {
      dif[i] = distribution(random);
      newsol[i] = sol[i] + dif[i] + bias[i];
    }
    clip(newsol, lower, upper);
    newfit = cec17_fitness(&newsol[0]); evals++;
    if (newfit < fitness) {
      sol = newsol; fitness = newfit; increm_bias(bias, dif);
      num_success++; num_failed = 0;
    } else if (evals < maxevals) {
      for (size_t i = 0; i < dim; i++) newsol[i] = sol[i] - dif[i] - bias[i];
      clip(newsol, lower, upper);
      newfit = cec17_fitness(&newsol[0]); evals++;
      if (newfit < fitness) {
        sol = newsol; fitness = newfit; decrement_bias(bias, dif);
        num_success++; num_failed = 0;
      } else {
        for (size_t i = 0; i < dim; i++) bias[i] /= 2;
        num_success = 0; num_failed++;
      }
    }
    if (num_success >= 5) { num_success = 0; delta *= 2; }
    else if (num_failed >= 3) { num_failed = 0; delta /= 2; }
  }
  return evals;
}

// Memetic MVO
template <class Random>
double mvo_memetic(int dim, int maxevals, double lower, double upper, Random &random) {
  const int N = 50;
  const double WEP_min = 0.2, WEP_max = 1.0, p = 6.0;
  const int   STAGNATION = 25;      // iterations without improvement that trigger it
  const int   LS_EVALS   = 60;      // evaluations per local search
  const double LS_DELTA  = 0.05;    // small initial step
  const double LS_PHASE  = 0.85;    // active only after 85% of the budget

  std::uniform_real_distribution<double> dis(lower, upper);
  std::uniform_real_distribution<double> unif(0.0, 1.0);

  vector<vector<double>> universes(N, vector<double>(dim));
  vector<double> inflation(N);
  for (int i = 0; i < N; i++)
    for (int d = 0; d < dim; d++) universes[i][d] = dis(random);

  int evals = 0;
  vector<double> best_universe(dim);
  double best_inflation = -1;
  for (int i = 0; i < N; i++) {
    inflation[i] = cec17_fitness(&universes[i][0]); evals++;
    if (best_inflation < 0 || inflation[i] < best_inflation) {
      best_inflation = inflation[i]; best_universe = universes[i];
    }
  }

  int max_iter = maxevals / N, iter = 0, stagn = 0;

  while (evals < maxevals) {
    iter++;
    double prev_best = best_inflation;
    double WEP = WEP_min + (double)iter / max_iter * (WEP_max - WEP_min);
    double TDR = 1.0 - pow((double)iter / max_iter, 1.0 / p);

    vector<int> idx(N); iota(idx.begin(), idx.end(), 0);
    sort(idx.begin(), idx.end(), [&](int a, int b){ return inflation[a] < inflation[b]; });
    vector<vector<double>> su(N); vector<double> si(N);
    for (int i = 0; i < N; i++) { su[i] = universes[idx[i]]; si[i] = inflation[idx[i]]; }

    double mn = *min_element(si.begin(), si.end()), mx = *max_element(si.begin(), si.end());
    vector<double> norm(N); double sum = 0;
    for (int i = 0; i < N; i++) { norm[i] = (mx>mn)?(si[i]-mn)/(mx-mn):0.0; sum += norm[i]; }
    vector<double> cum(N); double acc = 0;
    for (int i = 0; i < N; i++) { acc += (sum>0)?norm[i]/sum:1.0/N; cum[i] = acc; }

    double range = upper - lower;

    // Elitism: the best universe (i=0) is kept.
    for (int i = 1; i < N && evals < maxevals; i++) {
      vector<double> ns = su[i];
      for (int d = 0; d < dim; d++) {
        if (unif(random) < norm[i]) {
          int w = roulette_wheel(cum, unif(random));
          ns[d] = su[w][d];
        }
        if (unif(random) < WEP) {
          double r3 = unif(random), r4 = unif(random);
          // (1) symmetric step, without the "+ lower" term
          if (r3 < 0.5) ns[d] = best_universe[d] + TDR * range * r4;
          else          ns[d] = best_universe[d] - TDR * range * r4;
        }
      }
      clip(ns, lower, upper);
      double nf = cec17_fitness(&ns[0]); evals++;
      su[i] = ns; si[i] = nf;
      if (nf < best_inflation) { best_inflation = nf; best_universe = ns; }
    }
    universes = su; inflation = si;

    if (best_inflation < prev_best) stagn = 0; else stagn++;

    // (2) conservative local search (final phase and stalled)
    if (stagn >= STAGNATION && evals > LS_PHASE * maxevals && evals < maxevals) {
      int budget = min(LS_EVALS, maxevals - evals);
      vector<double> ls = best_universe;
      double lf = best_inflation;
      evals += soliswets(ls, lf, LS_DELTA, budget, lower, upper, random);
      if (lf < best_inflation) {       // accepted only if it improves
        best_inflation = lf; best_universe = ls;
        int worst = max_element(inflation.begin(), inflation.end()) - inflation.begin();
        universes[worst] = ls; inflation[worst] = lf;
      }
      stagn = 0;
    }
  }
  return best_inflation;
}

int main(int argc, char *argv[]) {
  // Usage: ./mvo_memetic [dimension ...]   (default: 10 30 50)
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
        // each run gets its own set of milestones in results_mvo_memetic/.
        cec17_init("mvo_memetic", funcid, dim);
        std::mt19937 gen(SEED + run);
        total += cec17_error(mvo_memetic(dim, 10000 * dim, -100.0, 100.0, gen));
      }
      cout << "mvo_memetic D" << dim << " F" << funcid << ": mean error "
           << scientific << total / RUNS << endl;
    }
  }
  return 0;
}
