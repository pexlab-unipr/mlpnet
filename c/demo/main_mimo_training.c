// This demo is designed to work together with
// the MATLAB script 'demo_peaks_mimo.m'.
#include "mlpnet.h"
#include "tictoc.h"
#include <stdio.h>
#include <stdlib.h>

#define n 1000
#define LM

int main(void)
{
  FILE* xt_file = fopen("../xt.bin", "rb");
  FILE* yt_file = fopen("../yt.bin", "rb");
  FILE* zt_file = fopen("../zt.bin", "rb");
  FILE* par_file = fopen("../par.bin", "wb");
  float* X = malloc(2 * n * sizeof(float));
  float* Y = malloc(3 * n * sizeof(float));
  float xti, yti, zti;
  int i, j, k, iter = 0;
  struct timespec tim;
  Mlpnet net;

  for (i = 0, j = 0, k = 0; k < n; k++) {
    fread(&xti, sizeof(float), 1, xt_file);
    fread(&yti, sizeof(float), 1, yt_file);
    fread(&zti, sizeof(float), 1, zt_file);
    X[i++] = xti;
    X[i++] = yti;
    Y[j++] = +zti;
    Y[j++] = -zti;
    Y[j++] = +zti * 0.1f;
  }
  fclose(xt_file);
  fclose(yt_file);
  fclose(zt_file);
  mlpnet_init(&net, (size_t[]) { 2, 10, 10, 10, 3 }, 3);
  tic(&tim);
#ifdef LM
  iter = mlpnet_train_lm(&net, X, Y, n, 0);
#else
  size_t m = net.sz[net.nh + 1];
  float* x, * y;
  float* P = calloc(net.np * net.np, sizeof(float));
  float* Q_diag = calloc(net.np, sizeof(float));
  float* R_diag = calloc(m, sizeof(float));
  float* work = calloc(2 * m * net.np + m * m, sizeof(float));
  for (i = 0; i < net.np; i++) {
    P[i + i * net.np] = 1.0f;
    Q_diag[i] = 1e-3f;
  }
  for (i = 0; i < m; i++) {
    R_diag[i] = 1e-3f;
  }
  for (k = 0; k < 10; k++) { // epochs
    x = X;
    y = Y;
    for (i = 0; i < n; i++, x += 2, y += 3) {
      mlpnet_update_ekf(&net, x, y, P, Q_diag, R_diag, work);
      iter++;
    }
  }
  free(P);
  free(Q_diag);
  free(R_diag);
  free(work);
#endif
  printf("Elapsed time: %f s\n", toc(&tim));
  printf("# iterations: %d\n", iter);
  fwrite(net.B[0], sizeof(float), net.np, par_file);
  fclose(par_file);
  free(X);
  free(Y);
  return 0;
}
