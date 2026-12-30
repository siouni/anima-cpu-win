#pragma once
#include "ggml.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_compute_params;
size_t ggml_fast_mul_mat_work_size(const struct ggml_tensor * dst, int n_tasks);
bool ggml_fast_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
#ifdef __cplusplus
}
#endif
