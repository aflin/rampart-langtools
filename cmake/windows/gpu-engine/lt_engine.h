/* lt_engine.h -- the C interface of a native-Windows GPU engine DLL
 * (langtools-engine-<flavor>.dll; see CMakeLists.txt here) beyond the llama,
 * ggml, mtmd and shim APIs it also exports.  Included by the engine (built
 * with MSVC) and by the modules using it (built with llvm-mingw).
 *
 * Hooks: the shims call back into their module -- lt_warn() into
 * rampart-llamacpp.c, clip_warn() into rampart-clip.c, get_thread_num() into
 * rampart.  A separately built DLL cannot link to those, so the engine defines
 * forwarders and each module hands over its own function when it loads.
 * Messages arrive formatted.
 *
 * CUDA queries: the GPU guard in rampart-llamacpp.c asks the CUDA runtime about
 * the device before loading a model.  CUDA's headers compile only with MSVC, so
 * on Windows the module asks the engine -- whose CUDA runtime is the one ggml
 * uses -- through lt_cuda_win.h, which maps those cuda* calls onto these. */
#ifndef LT_ENGINE_H
#define LT_ENGINE_H

#include <stddef.h>

#ifdef LT_ENGINE_BUILD
#define LT_ENGINE_API __declspec(dllexport)
#else
#define LT_ENGINE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Module side, not exported by the engine (lt_engine_load.c, compiled into
 * each module): load the engine DLL -- beside the module, finding its CUDA
 * runtime on PATH or in an installed CUDA <cuda_major>.x toolkit.  0, or -1
 * with a message in err.  Call before anything else from the engine (the
 * modules delay-load it). */
int lt_engine_load(const char *engine, int cuda_major, char *err, size_t errlen);

/* hooks (NULL leaves one unset; messages then go to stderr, thread num 0) */
LT_ENGINE_API void lt_engine_set_lt_warn(void (*fn)(const char *msg));
LT_ENGINE_API void lt_engine_set_clip_warn(void (*fn)(const char *msg));
LT_ENGINE_API void lt_engine_set_thread_num(int (*fn)(void));

/* CUDA runtime queries: cudaError_t values (0 = success) */
LT_ENGINE_API int         lt_cuda_get_device_count(int *n);
LT_ENGINE_API int         lt_cuda_get_device_props(int device, char *name, size_t namelen,
                                                   int *major, int *minor);
LT_ENGINE_API int         lt_cuda_driver_version(int *v);
LT_ENGINE_API const char *lt_cuda_error_string(int err);
LT_ENGINE_API int         lt_cuda_runtime_version(void);   /* CUDART_VERSION it was built with */

#ifdef __cplusplus
}
#endif

#endif
