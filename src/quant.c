#include "quant.h"
#include <math.h>

int8_t quantize_f32_to_i8(float value, float scale, int8_t zero_point) {
    if (scale == 0.0f) {
        return zero_point;
    }
    int32_t q = (int32_t)roundf(value / scale) + (int32_t)zero_point;

    if (q > 127) {
        return 127;
    }
    if (q < -128) {
        return -128;
    }
    return (int8_t)q;
}

float dequantize_i8_to_f32(int8_t q_value, float scale, int8_t zero_point) {
    return ((float)q_value - (float)zero_point) * scale;
}

void quantize_array(const float *src, Tensor_int8 *dst, size_t length) {
    if (src == NULL || dst == NULL || dst->data == NULL) {
        return;
    }
    for (size_t i = 0; i < length; i++) {
        dst->data[i] = quantize_f32_to_i8(src[i], dst->scale, dst->zero_point);
    }
}
