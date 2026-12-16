// Optimized version of the original model STAN/WK2/WK2_delta_pred.stan: same data, parameters, priors and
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

  // WK2 physics-informed kernel blocks, evaluated on time differences that are
  // computed once as data: D = t - t' and D2 = square(D).
  matrix k_PP(matrix D2, real rho, real alpha) {
    return square(alpha) * exp(-inv_square(rho) * D2);
  }
  matrix k_PI(matrix D, matrix D2, real rho, real alpha, real R, real C) {
    real rho_inv2 = inv_square(rho);
    return square(alpha) * (inv(R) + 2 * C * rho_inv2 * D) .* exp(-rho_inv2 * D2);
  }
  matrix k_II(matrix D2, real rho, real alpha, real R, real C) {
    real rho_inv2 = inv_square(rho);
    return square(alpha) * (inv_square(R) + square(C) * (2 * rho_inv2 - 4 * square(rho_inv2) * D2))
           .* exp(-rho_inv2 * D2);
  }
  // covariance of the distinct pressure and flow times, without noise
  matrix K_wk2_distinct(matrix D2PP, matrix DPI, matrix D2PI, matrix D2II,
                        real rho, real alpha, real R, real C) {
    int mP = rows(D2PP);
    int mI = rows(D2II);
    matrix[mP + mI, mP + mI] K;
    K[1:mP, 1:mP] = k_PP(D2PP, rho, alpha);
    K[1:mP, (mP + 1):(mP + mI)] = k_PI(DPI, D2PI, rho, alpha, R, C);
    K[(mP + 1):(mP + mI), 1:mP] = K[1:mP, (mP + 1):(mP + mI)]';
    K[(mP + 1):(mP + mI), (mP + 1):(mP + mI)] = k_II(D2II, rho, alpha, R, C);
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
  
  // posterior samples
  int N_samples;
  vector[N_samples] rho;
  vector[N_samples] alpha;
  vector[N_samples] sigmaP;
  vector[N_samples] sigmaI;
  vector[N_samples] rho_d;
  vector[N_samples] alpha_d;
  vector[N_samples] R;
  vector[N_samples] C;
  vector[N_samples] mu_wk2;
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
  // time differences: training x training
  matrix[mP, mP] D2PP = square(differences(uP, uP));
  matrix[mP, mI] DPI = differences(uP, uI);
  matrix[mP, mI] D2PI = square(DPI);
  matrix[mI, mI] D2II = square(differences(uI, uI));
  // prediction x training
  matrix[nP_pred, mP] D2_pP_P = square(differences(tP_pred, uP));
  matrix[nP_pred, mI] D_pP_I = differences(tP_pred, uI);
  matrix[nP_pred, mI] D2_pP_I = square(D_pP_I);
  matrix[nI_pred, mP] D_P_pI = differences(uP, tI_pred)'; // tP - tI_pred
  matrix[nI_pred, mP] D2_pI_P = square(D_P_pI);
  matrix[nI_pred, mI] D2_pI_I = square(differences(tI_pred, uI));
  // prediction x prediction
  matrix[nP_pred, nP_pred] D2_pP_pP = square(differences(tP_pred, tP_pred));
  matrix[nI_pred, nI_pred] D2_pI_pI = square(differences(tI_pred, tI_pred));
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
      matrix[mP + mI, mP + mI] K = K_wk2_distinct(D2PP, DPI, D2PI, D2II, rho[n], alpha[n], R[n], C[n]);
      matrix[nP_pred, mP] KP_x = k_PP(D2_pP_P, rho[n], alpha[n]) + k_PP(D2_pP_P, rho_d[n], alpha_d[n]);
      matrix[nP_pred, mI] KPI_x = k_PI(D_pP_I, D2_pP_I, rho[n], alpha[n], R[n], C[n]);
      matrix[nP_pred, N] qT_p;
      matrix[N, nP_pred] v_pred;
      K[1:mP, 1:mP] = K[1:mP, 1:mP] + k_PP(D2PP, rho_d[n], alpha_d[n]);
      L_K[n] = cholesky_decompose(add_diag(K[idx, idx], append_row(rep_vector(square(sigmaP[n]), nP),
                                                                   rep_vector(square(sigmaI[n]), nI))));
      // residual y - mu under this draw's prior mean
      vector[N] r = y - append_row(rep_vector(mu_wk2[n], nP), rep_vector(mu_wk2[n] / R[n], nI));
      K_div_y[n] = mdivide_right_tri_low(mdivide_left_tri_low(L_K[n], r)', L_K[n])';
      qT_p = append_col(KP_x[:, idxP], KPI_x[:, idxI]);
      v_pred = mdivide_left_tri_low(L_K[n], qT_p');
      f_P = multi_normal_rng(rep_vector(mu_wk2[n], nP_pred) + qT_p * K_div_y[n], add_diag(k_PP(D2_pP_pP, rho[n], alpha[n]) + k_PP(D2_pP_pP, rho_d[n], alpha_d[n]) - crossprod(v_pred), 1e-6));
      for (np in 1:nP_pred) {
        y_P[n, np] = normal_rng(f_P[np], sigmaP[n]);
      }
    }
    for (n in 1:N_samples) {
      matrix[nI_pred, mP] KIP_x = k_PI(D_P_pI, D2_pI_P, rho[n], alpha[n], R[n], C[n]);
      matrix[nI_pred, mI] KI_x = k_II(D2_pI_I, rho[n], alpha[n], R[n], C[n]);
      matrix[nI_pred, N] qT_I = append_col(KIP_x[:, idxP], KI_x[:, idxI]);
      matrix[N, nI_pred] v_pred = mdivide_left_tri_low(L_K[n], qT_I');
      f_I = multi_normal_rng(rep_vector(mu_wk2[n] / R[n], nI_pred) + qT_I * K_div_y[n], add_diag(k_II(D2_pI_pI, rho[n], alpha[n], R[n], C[n]) - crossprod(v_pred), 1e-6));
      for (np in 1:nI_pred) {
        y_I[n, np] = normal_rng(f_I[np], sigmaI[n]);
      }
    }
  }
}
