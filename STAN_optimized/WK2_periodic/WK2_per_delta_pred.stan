// Optimized version of the original model STAN/WK2_periodic/WK2_per_delta_pred.stan: same data, parameters, priors and
// outputs plus the posterior draws of mu_wk2; see STAN_optimized/README.md for what changed.
// The prediction equations (paper App. A.2, eqs. 15-16) condition on y - mu, where mu is the
// PI-GP prior mean [mu_wk2; mu_wk2 / R] of the fitted model, and add the mean back at the
// test points. The original program left mu out on both sides.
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

  // Periodic WK2 kernel blocks, evaluated on data computed once from the time
  // differences D = t - t': S = 2 sin^2(pi p D), SC = 4 pi p sin(pi p D) cos(pi p D),
  // A = 4 (pi p)^2 (cos^2 - sin^2) and B = 16 (pi p)^2 sin^2 cos^2.
  matrix per_S(matrix D, real p) {
    return 2 * square(sin(pi() * p * D));
  }
  matrix per_SC(matrix D, real p) {
    return 4 * pi() * p * (sin(pi() * p * D) .* cos(pi() * p * D));
  }
  matrix per_A(matrix D, real p) {
    return 4 * square(pi() * p) * (square(cos(pi() * p * D)) - square(sin(pi() * p * D)));
  }
  matrix per_B(matrix D, real p) {
    return 16 * square(pi() * p) * (square(sin(pi() * p * D)) .* square(cos(pi() * p * D)));
  }
  matrix k_PP(matrix S, real rho, real alpha) {
    return square(alpha) * exp(-inv_square(rho) * S);
  }
  matrix k_PI(matrix SC, matrix S, real rho, real alpha, real R, real C) {
    real rho_inv2 = inv_square(rho);
    return square(alpha) * (inv(R) + C * rho_inv2 * SC) .* exp(-rho_inv2 * S);
  }
  matrix k_II(matrix S, matrix A, matrix B, real rho, real alpha, real R, real C) {
    real rho_inv2 = inv_square(rho);
    return square(alpha) * (inv_square(R) + square(C) * (rho_inv2 * A - square(rho_inv2) * B))
           .* exp(-rho_inv2 * S);
  }
  // covariance of the distinct pressure and flow times, without noise
  matrix K_wk2_distinct(matrix SPP, matrix SCPI, matrix SPI, matrix SII, matrix AII, matrix BII,
                        real rho, real alpha, real R, real C) {
    int mP = rows(SPP);
    int mI = rows(SII);
    matrix[mP + mI, mP + mI] K;
    K[1:mP, 1:mP] = k_PP(SPP, rho, alpha);
    K[1:mP, (mP + 1):(mP + mI)] = k_PI(SCPI, SPI, rho, alpha, R, C);
    K[(mP + 1):(mP + mI), 1:mP] = K[1:mP, (mP + 1):(mP + mI)]';
    K[(mP + 1):(mP + mI), (mP + 1):(mP + mI)] = k_II(SII, AII, BII, rho, alpha, R, C);
    return K;
  }
}
data {
  int<lower=1> nP;
  int<lower=1> nI;
  int<lower=1> nP_pred;
  int<lower=1> nI_pred;
  vector[nP] tP;
  vector[nI] tI;
  vector[nP_pred] tP_pred;
  vector[nI_pred] tI_pred;
  vector[nP] yP;
  vector[nI] yI;
  real<lower=0> p;
  
  // posterior samples
  int N_samples;
  vector[N_samples] rho;
  vector[N_samples] alpha;
  vector[N_samples] sigmaP;
  vector[N_samples] sigmaI;
  vector[N_samples] R;
  vector[N_samples] C;
  vector[N_samples] mu_wk2;
  
  vector[N_samples] rho_d;
  vector[N_samples] alpha_d;
}
transformed data {
  int N = nP + nI;
  vector[N] y = append_row(yP, yI);
  int mP = n_distinct(tP);
  int mI = n_distinct(tI);
  vector[mP] uP = distinct_values(tP, mP);
  vector[mI] uI = distinct_values(tI, mI);
  array[nP] int idxP = distinct_index(tP, uP);
  array[nI] int idxI = distinct_index(tI, uI);
  array[N] int idx = append_array(idxP, shift(idxI, mP));
  // trigonometric terms of the periodic kernel: training x training
  matrix[mP, mP] SPP = per_S(differences(uP, uP), p);
  matrix[mP, mI] SCPI = per_SC(differences(uP, uI), p);
  matrix[mP, mI] SPI = per_S(differences(uP, uI), p);
  matrix[mI, mI] SII = per_S(differences(uI, uI), p);
  matrix[mI, mI] AII = per_A(differences(uI, uI), p);
  matrix[mI, mI] BII = per_B(differences(uI, uI), p);
  // prediction x training
  matrix[nP_pred, mP] S_pP_P = per_S(differences(tP_pred, uP), p);
  matrix[nP_pred, mI] SC_pP_I = per_SC(differences(tP_pred, uI), p);
  matrix[nP_pred, mI] S_pP_I = per_S(differences(tP_pred, uI), p);
  matrix[nI_pred, mP] SC_P_pI = per_SC(differences(uP, tI_pred)', p); // tP - tI_pred
  matrix[nI_pred, mP] S_pI_P = per_S(differences(tI_pred, uP), p);
  matrix[nI_pred, mI] S_pI_I = per_S(differences(tI_pred, uI), p);
  matrix[nI_pred, mI] A_pI_I = per_A(differences(tI_pred, uI), p);
  matrix[nI_pred, mI] B_pI_I = per_B(differences(tI_pred, uI), p);
  // prediction x prediction
  matrix[nP_pred, nP_pred] S_pP_pP = per_S(differences(tP_pred, tP_pred), p);
  matrix[nI_pred, nI_pred] S_pI_pI = per_S(differences(tI_pred, tI_pred), p);
  matrix[nI_pred, nI_pred] A_pI_pI = per_A(differences(tI_pred, tI_pred), p);
  matrix[nI_pred, nI_pred] B_pI_pI = per_B(differences(tI_pred, tI_pred), p);
}
parameters {
}
model {
}
generated quantities {
  vector[nP_pred] f_P;
  matrix[N_samples, nP_pred] y_P;
  vector[nI_pred] f_I;
  matrix[N_samples, nI_pred] y_I;
  {
    // The training covariance of each posterior draw is factorized once and
    // reused for the flow predictions. The draws are made in the same order as
    // in the original program: all pressure predictions, then all flow ones.
    array[N_samples] matrix[N, N] L_K;
    array[N_samples] vector[N] K_div_y;
    for (n in 1:N_samples) {
      matrix[mP + mI, mP + mI] K = K_wk2_distinct(SPP, SCPI, SPI, SII, AII, BII, rho[n], alpha[n], R[n], C[n]);
      matrix[nP_pred, mP] KP_x = k_PP(S_pP_P, rho[n], alpha[n]) + k_PP(S_pP_P, rho_d[n], alpha_d[n]);
      matrix[nP_pred, mI] KPI_x = k_PI(SC_pP_I, S_pP_I, rho[n], alpha[n], R[n], C[n]);
      matrix[nP_pred, N] qT_p;
      matrix[N, nP_pred] v_pred;
      K[1:mP, 1:mP] = K[1:mP, 1:mP] + k_PP(SPP, rho_d[n], alpha_d[n]);
      L_K[n] = cholesky_decompose(add_diag(K[idx, idx], append_row(rep_vector(square(sigmaP[n]), nP),
                                                                   rep_vector(square(sigmaI[n]), nI))));
      // residual y - mu under this draw's prior mean
      vector[N] r = y - append_row(rep_vector(mu_wk2[n], nP), rep_vector(mu_wk2[n] / R[n], nI));
      K_div_y[n] = mdivide_right_tri_low(mdivide_left_tri_low(L_K[n], r)', L_K[n])';
      qT_p = append_col(KP_x[:, idxP], KPI_x[:, idxI]);
      v_pred = mdivide_left_tri_low(L_K[n], qT_p');
      f_P = multi_normal_rng(rep_vector(mu_wk2[n], nP_pred) + qT_p * K_div_y[n], add_diag(k_PP(S_pP_pP, rho[n], alpha[n]) + k_PP(S_pP_pP, rho_d[n], alpha_d[n]) - crossprod(v_pred), 1e-6));
      for (np in 1:nP_pred) {
        y_P[n, np] = normal_rng(f_P[np], sigmaP[n]);
      }
    }
    for (n in 1:N_samples) {
      matrix[nI_pred, mP] KIP_x = k_PI(SC_P_pI, S_pI_P, rho[n], alpha[n], R[n], C[n]);
      matrix[nI_pred, mI] KI_x = k_II(S_pI_I, A_pI_I, B_pI_I, rho[n], alpha[n], R[n], C[n]);
      matrix[nI_pred, N] qT_I = append_col(KIP_x[:, idxP], KI_x[:, idxI]);
      matrix[N, nI_pred] v_pred = mdivide_left_tri_low(L_K[n], qT_I');
      f_I = multi_normal_rng(rep_vector(mu_wk2[n] / R[n], nI_pred) + qT_I * K_div_y[n], add_diag(k_II(S_pI_pI, A_pI_pI, B_pI_pI, rho[n], alpha[n], R[n], C[n]) - crossprod(v_pred), 1e-6));
      for (np in 1:nI_pred) {
        y_I[n, np] = normal_rng(f_I[np], sigmaI[n]);
      }
    }
  }
}
