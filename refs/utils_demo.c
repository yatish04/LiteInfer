#include <stdio.h>

#include "utils.h"

// Small standalone driver to eyeball the reference matmul output.
// Expected: 70 80 90 / 158 184 210
int main(void) {
    int m = 2, n = 3, k = 4;
    int a_size = m * k;
    int b_size = k * n;
    int c_size = m * n;
    float A[a_size];
    float B[b_size];
    float C[c_size];
    for (int i = 0; i < a_size; i++) {
        A[i] = i + 1;
    }
    for (int i = 0; i < b_size; i++) {
        B[i] = i + 1;
    }
    for (int i = 0; i < c_size; i++) {
        C[i] = 0;
    }
    matrix_multiply(A, B, C, m, n, k);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            printf("%f ", C[i * n + j]);
        }
        printf("\n");
    }
    return 0;
}
