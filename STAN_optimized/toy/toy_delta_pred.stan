// Optimized version of the original model STAN/toy/toy_delta_pred.stan: same data, parameters, priors and
// outputs; see STAN_optimized/README.md for what changed.
functions {
  // Distinct values of t (in order of first appearance) and the position of
  // each t[i] among them. Repeated time points, such as two cardiac cycles on
  // the same grid, then cost one kernel evaluation instead of several.
  int n_distinct(vector t) {
    int m = 0;
    for (i in 1:rows(t)) {
      int seen = 0;
      for (j in 1:(i - 1)) {
        if (t[j] == t[i]) {
          seen = 1;
          break;
        }
      }
      m += 1 - seen;
    }
    return m;
  }
  vector distinct_values(vector t, int m) {
    vector[m] u;
    int k = 0;
    for (i in 1:rows(t)) {
      int seen = 0;
      for (j in 1:k) {
        if (u[j] == t[i]) {
          seen = 1;
          break;
        }
      }
      if (seen == 0) {
        k += 1;
        u[k] = t[i];
      }
    }
    return u;
  }
  array[] int distinct_index(vector t, vector u) {
    array[rows(t)] int idx;
    for (i in 1:rows(t)) {
      for (j in 1:rows(u)) {
        if (u[j] == t[i]) {
          idx[i] = j;
          break;
        }
      }
    }
    return idx;
  }
  array[] int shift(array[] int a, int k) {
    array[size(a)] int b;
    for (i in 1:size(a)) {
      b[i] = a[i] + k;
    }
    return b;
  }
  // a[i] - b[j]
  matrix differences(vector a, vector b) {
    return rep_matrix(a, rows(b)) - rep_matrix(b', rows(a));
  }

  // gp_exp_quad_cov(x, alpha, l) = alpha^2 exp(-d^2 / (2 l^2)); with
  // l = rho / sqrt(2) it is the original kernel alpha^2 exp(-d^2 / rho^2).
}
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
  
  int<lower=0> N_pred;
  vector[N_pred] x_pred;
}
transformed data {
  int N_tot = N + N_pred;
  vector[N_tot] x_tot = append_row(x, x_pred);
  real sqrt2 = sqrt(2);
  int m = n_distinct(x_tot);
  vector[m] xd = distinct_values(x_tot, m);
  array[m] real xu = to_array_1d(xd);
  array[N_tot] int idx = distinct_index(x_tot, xd);
}
parameters {
  real<lower=0, upper=5> u; // physical parameter
  real<lower=0, upper=2> sigma; // noise parameter
  real<lower=0, upper=4> alpha; // marginal sd (delta)
  real<lower=0, upper=6> rho; // length scale (delta)
  // predictions
  vector[N_pred] y_pred;
}
model {
  matrix[m, m] K = gp_exp_quad_cov(xu, alpha, rho / sqrt2);
  matrix[N_tot, N_tot] L_cov = cholesky_decompose(add_diag(K[idx, idx], square(sigma)));
  // priors
  u ~ normal(1, 2);
  append_row(y, y_pred) ~ multi_normal_cholesky(5 * exp(-u * x_tot), L_cov);
}
