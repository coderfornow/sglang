#pragma once
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>

#include <algorithm>
#include <cstring>

// Portable scalar reductions; they work on typed values, so byte order does not matter.
template <typename T>
inline void reduce_buffers(int start_elements, int num_elements, char* to_buffer, char** buffers, int world_size) {
  T* to = reinterpret_cast<T*>(to_buffer) + start_elements;
#pragma omp parallel for
  for (int i = 0; i < num_elements; i++) {
    float val = 0.0f;
    for (int j = 0; j < world_size; j++) {
      val += static_cast<float>(reinterpret_cast<const T*>(buffers[j])[start_elements + i]);
    }
    to[i] = static_cast<T>(val);
  }
}

inline void reduce_bf16_buffers(int start_elements, int num_elements, char* to_buffer, char** buffers, int world_size) {
  reduce_buffers<c10::BFloat16>(start_elements, num_elements, to_buffer, buffers, world_size);
}

inline void reduce_fp16_buffers(int start_elements, int num_elements, char* to_buffer, char** buffers, int world_size) {
  reduce_buffers<c10::Half>(start_elements, num_elements, to_buffer, buffers, world_size);
}

inline void reduce_fp32_buffers(int start_elements, int num_elements, char* to_buffer, char** buffers, int world_size) {
  reduce_buffers<float>(start_elements, num_elements, to_buffer, buffers, world_size);
}

inline void parallel_memcpy(void* to, void* from, size_t n_bytes) {
  constexpr size_t kChunk = 64 * 1024;
  const size_t n_chunks = (n_bytes + kChunk - 1) / kChunk;
#pragma omp parallel for
  for (size_t c = 0; c < n_chunks; c++) {
    const size_t offset = c * kChunk;
    std::memcpy(static_cast<char*>(to) + offset, static_cast<char*>(from) + offset, std::min(kChunk, n_bytes - offset));
  }
}
