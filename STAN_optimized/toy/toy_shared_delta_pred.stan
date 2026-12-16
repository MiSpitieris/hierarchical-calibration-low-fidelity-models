// Optimized version of the original model STAN/toy/toy_shared_delta_pred.stan: same data, parameters, priors and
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
  int<lower=1> N; // number of observations per individual
  int<lower=1> Ns; // number of individuals 
  array[Ns] int<lower=1, upper=Ns> id; // individual id
  matrix[Ns, N] x; // individual input vector
  matrix[Ns, N] y; // matrix of all individual outputs
  // predictions
  int<lower=0> N_pred;
  matrix[Ns, N_pred] x_pred;
}
transformed data {
  int N_tot = N + N_pred;
  matrix[Ns, N_tot] x_tot = append_col(x, x_pred);
  real sqrt2 = sqrt(2);
  // distinct inputs of every individual: xu[s, 1:m[s]]
  array[Ns] int m;
  array[Ns, N_tot] int idx;
  array[Ns, N_tot] real xu;
  for (s in 1:Ns) {
    m[s] = n_distinct(to_vector(x_tot[s]));
    {
      vector[m[s]] xd = distinct_values(to_vector(x_tot[s]), m[s]);
      idx[s] = distinct_index(to_vector(x_tot[s]), xd);
      xu[s] = rep_array(0.0, N_tot);
      xu[s, 1:m[s]] = to_array_1d(xd);
    }
  }
}
parameters {
  // non-centered parameterization parameters
  array[Ns] real<lower=0, upper=3.0> u_tilde;
  array[Ns] real rho_tilde; // non-centered sd of rho (delta process)
  array[Ns] real alpha_tilde; // non-centered sd of alpha (delta precess)
  real<lower=0> sigma; // same noise across individuals
  
  // Global-level parameters for delta 
  real<lower=0> rho_m; // median of individual log-normal
  real<lower=0> rho_s; //sd of of individual log-normal
  real<lower=0> alpha_m; // median of alpha log-normal
  real<lower=0> alpha_s; //sd of alpha log-normal
  
  // Global-level parameters for u
  real<lower=0.5, upper=1.8> mu;
  real<lower=1, upper=2> tau;
  // predictions
  matrix[Ns, N_pred] y_pred;
}
transformed parameters {
  array[Ns] real<lower=0> u; // physical parameters
  array[Ns] real<lower=0> rho; // length scale
  array[Ns] real<lower=0> alpha; // marginal standard deviation
  // Non-centered parameterization of individual parameters
  for (s in 1 : Ns) {
    rho[s] = exp(log(rho_m) + rho_s * rho_tilde[s]);
    alpha[s] = exp(log(alpha_m) + alpha_s * alpha_tilde[s]);
    u[s] = mu + tau * u_tilde[s];
  }
}
model {
  // priors
  rho_m ~ inv_gamma(2, 0.5);
  alpha_m ~ normal(0, 2);
  rho_s ~ normal(0, 0.5);
  alpha_s ~ normal(0, 0.5);
  rho_tilde ~ normal(0, 1);
  alpha_tilde ~ normal(0, 1);
  u_tilde ~ normal(0, 1);

  // likelihood, one individual at a time
  for (i in 1:Ns) {
    int s = id[i];
    matrix[m[s], m[s]] K = gp_exp_quad_cov(xu[s, 1:m[s]], alpha[s], rho[s] / sqrt2);
    append_col(y[i], y_pred[i]) ~ multi_normal_cholesky(5 * exp(-u[id[i]] * x_tot[i]),
                                  cholesky_decompose(add_diag(K[idx[s], idx[s]], square(sigma))));
  }
}
