/* lt_cuda_win.h -- stands in for <cuda_runtime.h> in rampart-llamacpp.c on
 * native Windows GPU flavors.  That file is built with llvm-mingw, and CUDA's
 * headers compile only with MSVC; the few runtime calls its GPU guard makes are
 * answered by the engine DLL instead (lt_engine.h), whose CUDA runtime is the
 * one ggml uses.  Just what the guard needs: a device count, a device's name
 * and compute capability, the driver's CUDA version, error strings, and the
 * CUDA version the engine was built with. */
#ifndef LT_CUDA_WIN_H
#define LT_CUDA_WIN_H

#include "lt_engine.h"

typedef int cudaError_t;
#define cudaSuccess 0

struct cudaDeviceProp {
    char name[256];
    int  major;
    int  minor;
};

#define cudaGetDeviceCount(n)        lt_cuda_get_device_count(n)
#define cudaGetDeviceProperties(p, d) \
    lt_cuda_get_device_props((d), (p)->name, sizeof (p)->name, &(p)->major, &(p)->minor)
#define cudaDriverGetVersion(v)      lt_cuda_driver_version(v)
#define cudaGetErrorString(e)        lt_cuda_error_string(e)
#define CUDART_VERSION               (lt_cuda_runtime_version())

#endif
