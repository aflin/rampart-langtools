/* Stand-in for cuBLAS's cublas_v2.h in rampart-faiss_<flavor>.so on native
 * Windows (see cuda_runtime_api.h here): faiss's GPU C API headers only name an
 * opaque cuBLAS handle.  Declared as cuBLAS declares it. */
#ifndef LT_CUDA_SHIM_CUBLAS_V2_H
#define LT_CUDA_SHIM_CUBLAS_V2_H
#include "cuda_runtime_api.h"
typedef struct cublasContext *cublasHandle_t;
#endif
