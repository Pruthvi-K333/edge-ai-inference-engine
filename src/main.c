#include <stdio.h>
#include <stdint.h>
#include "arena.h"
#include "tensor.h"
#include "quant.h"
#include "layers.h"

#define ARENA_SIZE 1024

int main(void) {
    static uint8_t static_ram[ARENA_SIZE];
    MemoryArena arena;
    arena_init(&arena, static_ram, ARENA_SIZE);

    float raw_input[3]   = {0.8f, -0.5f, 1.2f};
    float raw_weights[6] = {0.5f, -0.4f, 0.9f,
                           -0.7f,  0.2f, 0.3f};
    int32_t bias[2]      = {10, -5};

    Tensor_int8 input   = {(int8_t *)arena_alloc(&arena, 3), 1, 3, 0.05f, 0};
    Tensor_int8 weights = {(int8_t *)arena_alloc(&arena, 6), 2, 3, 0.05f, 0};
    Tensor_int8 output  = {(int8_t *)arena_alloc(&arena, 2), 1, 2, 0.05f, 0};

    if (input.data == NULL || weights.data == NULL || output.data == NULL) {
        printf("Memory Arena allocation failed!\n");
        return 1;
    }

    quantize_array(raw_input, &input, 3);
    quantize_array(raw_weights, &weights, 6);

    fused_linear_relu_i8(&input, &weights, bias, &output);

    printf("Edge AI Engine Inference Complete!\n");
    printf("RAM Used in Static Arena: %zu / %d bytes (75%% memory saved vs float32)\n",
           arena.offset, ARENA_SIZE);

    for (uint16_t i = 0; i < output.cols; i++) {
        float final_score = dequantize_i8_to_f32(output.data[i], output.scale, output.zero_point);
        printf("Neuron %u -> Quantized INT8: %d | Dequantized Float: %.3f\n",
               i, output.data[i], final_score);
    }

    arena_reset(&arena);
    printf("Arena reset cleanly. Current offset: %zu\n", arena.offset);

    return 0;
}
