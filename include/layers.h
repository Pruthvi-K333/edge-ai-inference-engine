#ifndef LAYERS_H
#define LAYERS_H

#include <stdint.h>
#include "tensor.h"

void fused_linear_relu_i8(const Tensor_int8 *input,
                          const Tensor_int8 *weights,
                          const int32_t *bias,
                          Tensor_int8 *output);

#endif
