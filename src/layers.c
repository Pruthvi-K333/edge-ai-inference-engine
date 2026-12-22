#include "layers.h"
#include "quant.h"

void fused_linear_relu_i8(const Tensor_int8 *input,
                          const Tensor_int8 *weights,
                          const int32_t *bias,
                          Tensor_int8 *output) {
    if (input == NULL || weights == NULL || output == NULL) {
        return;
    }

    uint16_t in_features = input->cols;
    uint16_t out_features = weights->rows;

    for (uint16_t o = 0; o < out_features; o++) {
        int32_t acc = (bias != NULL) ? bias[o] : 0;

        for (uint16_t i = 0; i < in_features; i++) {
            int32_t in_val = (int32_t)input->data[i] - (int32_t)input->zero_point;
            int32_t w_val  = (int32_t)weights->data[o * in_features + i] - (int32_t)weights->zero_point;
            acc += in_val * w_val;
        }

        if (acc < 0) {
            acc = 0;
        }

        float real_val = (float)acc * (input->scale * weights->scale);
        output->data[o] = quantize_f32_to_i8(real_val, output->scale, output->zero_point);
    }
}
