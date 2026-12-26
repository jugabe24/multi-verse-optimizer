// MVO with diversity-driven restarts (CHC style).
// MVO converges quickly and then stalls: the population collapses onto the best
// universe and loses the diversity it needs to escape local optima. When
// diversity falls below a threshold and the search has stalled, a CHC-style
// cataclysm keeps the best universe and regenerates the rest.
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
  for (unsigned i = 0; i < cumprob.size(); i++) {
    if (r <= cumprob[i]) return i;
  }
  return cumprob.size() - 1;
}

// Diversity: mean Euclidean distance from the universes to the best one,
// normalised to [0,1] by dividing by (range * sqrt(dim)).
double population_diversity(const vector<vector<double>> &universes,
                            const vector<double> &best, double range) {
  int N = universes.size();
  int dim = best.size();
  double acc = 0.0;
  for (int i = 0; i < N; i++) {
    double s = 0.0;
    for (int d = 0; d < dim; d++) {
      double diff = universes[i][d] - best[d];
      s += diff * diff;
    }
    acc += sqrt(s);
  }
  return acc / (N * range * sqrt((double)dim));
}

template <class Random>
double mvo_restart(int dim, int maxevals, double lower, double upper, Random &random) {
  const int N = 50;
  const double WEP_min = 0.2;
  const double WEP_max = 1.0;
  const double p = 6.0;

  // Restart parameters
  const double DIV_THRESHOLD = 0.05; // diversity below this counts as collapsed
  const double DIV_RATE      = 0.35; // fraction of variables randomised in a restart
  const int    MIN_GAP       = 20;   // minimum iterations between restarts
  const int    STAG          = 30;   // iterations without improvement needed to restart
  const double RESTART_PHASE = 0.50; // restarts only in the first half of the budget

  std::uniform_real_distribution<double> dis(lower, upper);
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  double range = upper - lower;

  vector<vector<double>> universes(N, vector<double>(dim));
  vector<double> inflation(N);
  for (int i = 0; i < N; i++)
    for (int d = 0; d < dim; d++) universes[i][d] = dis(random);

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

  int max_iter = maxevals / N;
  int iter = 0;
  int last_restart = -MIN_GAP;
  int stagn = 0;                    // iterations without improving the best universe
  int iter0 = 0;                    // iteration where the current cycle began

  while (evals < maxevals) {
    iter++;
    double best_before = best_inflation;

    // WEP and TDR follow a local clock that restarts after each cataclysm, so
    // every cycle goes through the full exploration-to-exploitation sweep.
    double prog = (double)(iter - iter0) / (double)(max_iter - iter0);
    if (prog > 1.0) prog = 1.0;
    double WEP = WEP_min + prog * (WEP_max - WEP_min);
    double TDR = 1.0 - pow(prog, 1.0 / p);

    vector<int> idx(N);
    iota(idx.begin(), idx.end(), 0);
    sort(idx.begin(), idx.end(), [&](int a, int b) {
      return inflation[a] < inflation[b];
    });

    vector<vector<double>> sorted_u(N);
    vector<double> sorted_inf(N);
    for (int i = 0; i < N; i++) {
      sorted_u[i] = universes[idx[i]];
      sorted_inf[i] = inflation[idx[i]];
    }

    double mn = *min_element(sorted_inf.begin(), sorted_inf.end());
    double mx = *max_element(sorted_inf.begin(), sorted_inf.end());
    vector<double> norm(N);
    double sum = 0.0;
    for (int i = 0; i < N; i++) {
      norm[i] = (mx > mn) ? (sorted_inf[i] - mn) / (mx - mn) : 0.0;
      sum += norm[i];
    }
    vector<double> cumprob(N);
    double acc = 0.0;
    for (int i = 0; i < N; i++) {
      acc += (sum > 0) ? norm[i] / sum : 1.0 / N;
      cumprob[i] = acc;
    }

    for (int i = 0; i < N && evals < maxevals; i++) {
      vector<double> newsol = sorted_u[i];
      for (int d = 0; d < dim; d++) {
        double r1 = unif(random);
        if (r1 < norm[i]) {
          int white = roulette_wheel(cumprob, unif(random));
          newsol[d] = sorted_u[white][d];
        }
        double r2 = unif(random);
        if (r2 < WEP) {
          double r3 = unif(random);
          double r4 = unif(random);
          if (r3 < 0.5) newsol[d] = best_universe[d] + TDR * (range * r4 + lower);
          else          newsol[d] = best_universe[d] - TDR * (range * r4 + lower);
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

    universes = sorted_u;
    inflation = sorted_inf;

    // Update the stagnation counter
    if (best_inflation < best_before - 1e-12) stagn = 0;
    else                                      stagn++;

    // Restart only if the population has collapsed and the search has stalled,
    // so runs that are still converging are left alone.
    double diversity = population_diversity(universes, best_universe, range);
    if (diversity < DIV_THRESHOLD && stagn >= STAG
        && iter - last_restart >= MIN_GAP
        && evals < RESTART_PHASE * maxevals) {
      // Cataclysm: keep the best and regenerate the rest by randomising a
      // fraction DIV_RATE of the variables over the whole range.
      universes[0] = best_universe;
      inflation[0] = best_inflation;
      for (int i = 1; i < N && evals < maxevals; i++) {
        for (int d = 0; d < dim; d++) {
          if (unif(random) < DIV_RATE) universes[i][d] = dis(random);
          else                          universes[i][d] = best_universe[d];
        }
        clip(universes[i], lower, upper);
        inflation[i] = cec17_fitness(&universes[i][0]);
        evals++;
        if (inflation[i] < best_inflation) {
          best_inflation = inflation[i];
          best_universe = universes[i];
        }
      }
      last_restart = iter;
      iter0 = iter;       // restart the WEP/TDR clock (new cycle)
      stagn = 0;
    }
  }

  return best_inflation;
}

int main(int argc, char *argv[]) {
  // Usage: ./mvo_restart [dimension ...]   (default: 10 30 50)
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
        // each run gets its own set of milestones in results_mvo_restart/.
        cec17_init("mvo_restart", funcid, dim);
        std::mt19937 gen(SEED + run);
        total += cec17_error(mvo_restart(dim, 10000 * dim, -100.0, 100.0, gen));
      }
      cout << "mvo_restart D" << dim << " F" << funcid << ": mean error "
           << scientific << total / RUNS << endl;
    }
  }
  return 0;
}
