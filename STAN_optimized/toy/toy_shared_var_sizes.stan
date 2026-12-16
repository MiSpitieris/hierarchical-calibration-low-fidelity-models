// Optimized version of the original model STAN/toy/toy_shared_var_sizes.stan: same data, parameters, priors and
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
  int<lower=1> N; //number of total obervations
  int<lower=1> Ns; //number of individuals
  // int<lower=1> n_ns; //number of observations per individual 
  array[Ns] int<lower=1, upper=Ns> id; //individual ids
  array[Ns] int<lower=1> id_ind; //indicator for the segment function
  array[Ns] int<lower=1> id_size; //individual data sizes
  // vector[N] x; //same across all individuals (e.g. time)
  vector[N] x; //input data
  row_vector[N] y; //output data
}
transformed data {
  real sqrt2 = sqrt(2);
  int n_max = max(id_size);
  // distinct inputs of every individual's segment: xu[i, 1:m[i]]
  array[Ns] int m;
  array[Ns, n_max] int idx;
  array[Ns, n_max] real xu;
  for (i in 1:Ns) {
    vector[id_size[i]] xs = segment(x, id_ind[i], id_size[i]);
    m[i] = n_distinct(xs);
    {
      vector[m[i]] xd = distinct_values(xs, m[i]);
      idx[i] = rep_array(1, n_max);
      idx[i, 1:id_size[i]] = distinct_index(xs, xd);
      xu[i] = rep_array(0.0, n_max);
      xu[i, 1:m[i]] = to_array_1d(xd);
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

  // likelihood
  for (i in 1:Ns) {
    int n = id_size[i];
    matrix[m[i], m[i]] K = gp_exp_quad_cov(xu[i, 1:m[i]], alpha[i], rho[i] / sqrt2);
    segment(y, id_ind[i], n) ~ multi_normal_cholesky(5 * exp(-u[id[i]] * segment(x, id_ind[i], n)),
                                                     cholesky_decompose(add_diag(K[idx[i, 1:n], idx[i, 1:n]],
                                                                                 square(sigma))));
  }
}
