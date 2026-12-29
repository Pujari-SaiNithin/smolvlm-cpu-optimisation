import os

import torch
from torch.utils.cpp_extension import load_inline

kernel_source_code = r"""
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <immintrin.h>
#include <cstdint>

// 8 BF16 values (16 bytes) -> 8 exact FP32 values (append 16 zero bits)
static inline __m256 load_bfloat16_as_float32(const uint16_t* source_pointer) {
    __m128i raw_bfloat16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(source_pointer));
    __m256i widened_values = _mm256_cvtepu16_epi32(raw_bfloat16);
    return _mm256_castsi256_ps(_mm256_slli_epi32(widened_values, 16));
}

static inline float horizontal_sum(__m256 eight_values) {
    __m128 lower_half = _mm256_castps256_ps128(eight_values);
    __m128 upper_half = _mm256_extractf128_ps(eight_values, 1);
    __m128 four_values = _mm_add_ps(lower_half, upper_half);
    four_values = _mm_hadd_ps(four_values, four_values);
    four_values = _mm_hadd_ps(four_values, four_values);
    return _mm_cvtss_f32(four_values);
}

// output[..., row] = sum over column of weight[row, column] * input[..., column]
// weight: BF16 [output_size, input_size], input: FP32 [..., input_size]
torch::Tensor bfloat16_weight_matrix_vector_product(torch::Tensor input_vectors, torch::Tensor weight_bfloat16) {
    TORCH_CHECK(weight_bfloat16.scalar_type() == torch::kBFloat16, "weight must be bfloat16");
    TORCH_CHECK(input_vectors.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(weight_bfloat16.is_contiguous(), "weight must be contiguous");
    const int64_t output_size = weight_bfloat16.size(0);
    const int64_t input_size = weight_bfloat16.size(1);
    TORCH_CHECK(input_size % 32 == 0, "input size must be a multiple of 32");

    torch::Tensor input_matrix = input_vectors.contiguous().reshape({-1, input_size});
    const int64_t number_of_vectors = input_matrix.size(0);
    torch::Tensor output_matrix = torch::empty({number_of_vectors, output_size}, input_matrix.options());

    const uint16_t* weight_pointer = reinterpret_cast<const uint16_t*>(weight_bfloat16.data_ptr<at::BFloat16>());
    const float* input_pointer = input_matrix.data_ptr<float>();
    float* output_pointer = output_matrix.data_ptr<float>();

    // split the output rows across PyTorch's own threads (respects torch.set_num_threads)
    at::parallel_for(0, output_size, 64, [&](int64_t row_begin, int64_t row_end) {
        for (int64_t row_index = row_begin; row_index < row_end; row_index++) {
            const uint16_t* weight_row = weight_pointer + row_index * input_size;
            for (int64_t vector_index = 0; vector_index < number_of_vectors; vector_index++) {
                const float* input_row = input_pointer + vector_index * input_size;
                // 4 independent accumulators keep the FMA units busy
                __m256 accumulator_0 = _mm256_setzero_ps();
                __m256 accumulator_1 = _mm256_setzero_ps();
                __m256 accumulator_2 = _mm256_setzero_ps();
                __m256 accumulator_3 = _mm256_setzero_ps();
                for (int64_t column_index = 0; column_index < input_size; column_index += 32) {
                    accumulator_0 = _mm256_fmadd_ps(load_bfloat16_as_float32(weight_row + column_index),
                                                    _mm256_loadu_ps(input_row + column_index), accumulator_0);
                    accumulator_1 = _mm256_fmadd_ps(load_bfloat16_as_float32(weight_row + column_index + 8),
                                                    _mm256_loadu_ps(input_row + column_index + 8), accumulator_1);
                    accumulator_2 = _mm256_fmadd_ps(load_bfloat16_as_float32(weight_row + column_index + 16),
                                                    _mm256_loadu_ps(input_row + column_index + 16), accumulator_2);
                    accumulator_3 = _mm256_fmadd_ps(load_bfloat16_as_float32(weight_row + column_index + 24),
                                                    _mm256_loadu_ps(input_row + column_index + 24), accumulator_3);
                }
                __m256 total_accumulator = _mm256_add_ps(_mm256_add_ps(accumulator_0, accumulator_1),
                                                         _mm256_add_ps(accumulator_2, accumulator_3));
                output_pointer[vector_index * output_size + row_index] = horizontal_sum(total_accumulator);
            }
        }
    });

    std::vector<int64_t> output_shape = input_vectors.sizes().vec();
    output_shape.back() = output_size;
    return output_matrix.reshape(output_shape);
}
"""

build_directory = os.path.expanduser("~/smolvlm_optimization/build/bfloat16_kernel")
os.makedirs(build_directory, exist_ok=True)

compiled_kernel_module = load_inline(
    name="bfloat16_matrix_vector_kernel",
    cpp_sources=[kernel_source_code],
    functions=["bfloat16_weight_matrix_vector_product"],
    extra_cflags=["-O3", "-mavx2", "-mfma"],
    build_directory=build_directory,
    verbose=False,
)

bfloat16_weight_matrix_vector_product = compiled_kernel_module.bfloat16_weight_matrix_vector_product