#include "utils.h"

void matrix_multiply(const float* A, const float* B, float* C, int m, int n,
                     int k) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            for (int l = 0; l < k; l++) {
                C[i * n + j] += A[i * k + l] * B[l * n + j];
            }
        }
    }
}
