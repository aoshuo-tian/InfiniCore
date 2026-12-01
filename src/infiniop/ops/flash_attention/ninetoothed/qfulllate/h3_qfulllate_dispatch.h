#pragma once

#include <stdint.h>

#include "h3_large_d128_bf16_m64n16w4i32_qfulllate.h"

static int h3_qfulllate_span(NineToothedTensor tensor, uint64_t *bytes) {
    const uint64_t expected[] = {1, 7, 27570, 128};
    const uint64_t limit = INT32_MAX / 2 - 1;
    uint64_t span = 0;
    if (!tensor.data || !tensor.shape || !tensor.strides || (uintptr_t)tensor.data % 16) return 0;
    for (int axis = 0; axis < 4; ++axis) {
        const int64_t stride = tensor.strides[axis];
        if (tensor.shape[axis] != expected[axis] || stride <= 0 || stride > INT32_MAX
            || (axis == 3 ? stride != 1 : stride % 16 != 0)) return 0;
        if (tensor.shape[axis] - 1 > (limit - span) / (uint64_t)stride) return 0;
        span += (tensor.shape[axis] - 1) * (uint64_t)stride;
    }
    *bytes = (span + 1) * 2;
    return (uintptr_t)tensor.data <= UINTPTR_MAX - *bytes;
}

static int h3_qfulllate_eligible(NineToothedTensor query, NineToothedTensor key,
                                 NineToothedTensor value, NineToothedTensor lengths,
                                 NineToothedTensor output) {
    if (!lengths.data || !lengths.shape || !lengths.strides || lengths.shape[0] != 1
        || lengths.strides[0] != 1 || (uintptr_t)lengths.data % 16) return 0;
    const NineToothedTensor tensors[] = {query, key, value, output};
    uint64_t bytes[4];
    for (int index = 0; index < 4; ++index) {
        if (!h3_qfulllate_span(tensors[index], &bytes[index])) return 0;
    }
    const uintptr_t begin = (uintptr_t)output.data;
    const uintptr_t end = begin + bytes[3];
    for (int index = 0; index < 3; ++index) {
        const uintptr_t input = (uintptr_t)tensors[index].data;
        if (begin < input + bytes[index] && input < end) return 0;
    }
    const uintptr_t length = (uintptr_t)lengths.data;
    return length <= UINTPTR_MAX - sizeof(int32_t)
        && !(begin < length + sizeof(int32_t) && length < end);
}
