#ifndef TENSOR_H
#define TENSOR_H
#include<stdint.h>

typedef struct
{
  int8_t *data;
  uint16_t rows;
  uint16_t cols;
  float scale;
  int8_t zero_point;
}Tensor_int8;
#endif
