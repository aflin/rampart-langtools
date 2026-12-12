/* Stand-in for CUDA's cuda_runtime_api.h in rampart-faiss_<flavor>.so on native
 * Windows: that module is built with llvm-mingw, CUDA's headers need MSVC, and
 * faiss's GPU C API headers (c_api/gpu) only name an opaque stream handle.
 * Declared as CUDA declares it.  (cmake/windows/gpu.cmake) */
#ifndef LT_CUDA_SHIM_RUNTIME_API_H
#define LT_CUDA_SHIM_RUNTIME_API_H
typedef struct CUstream_st *cudaStream_t;
#endif
