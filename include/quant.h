#ifndef QUANT_H
#define QUANT_H

#include <stdint.h>
#include <stddef.h>
#include "tensor.h"

int8_t quantize_f32_to_i8(float value, float scale, int8_t zero_point);
float dequantize_i8_to_f32(int8_t q_value, float scale, int8_t zero_point);
void quantize_array(const float *src, Tensor_int8 *dst, size_t length);

#endif
