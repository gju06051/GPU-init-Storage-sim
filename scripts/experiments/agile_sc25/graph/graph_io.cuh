#pragma once

#include <cuda_runtime.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace graph_io {
inline void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

template<class T> T* upload(const std::vector<T>& v) {
    T* p;
    check(cudaMalloc(&p, sizeof(T) * v.size()));
    check(cudaMemcpy(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
    return p;
}

template<class T> std::vector<T> read_file(const std::string& file) {
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    const auto n = f.tellg();
    if (!f || n <= 0 || n % sizeof(T)) throw std::runtime_error("invalid data file " + file);
    std::vector<T> result(n / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(result.data()), n);
    if (!f) throw std::runtime_error("short read " + file);
    return result;
}

} // namespace graph_io
