/* lt_engine.h -- loading a native-Windows GPU engine DLL: the faiss engine,
 * langtools-faiss-<flavor>.dll (see CMakeLists.txt here), built with MSVC and
 * used by rampart-faiss_<flavor>.so, built with llvm-mingw, through faiss's C API. */
#ifndef LT_ENGINE_H
#define LT_ENGINE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* lt_engine_load.c, compiled into the module: load the engine DLL -- beside
 * the module, finding its CUDA runtime on PATH or in an installed CUDA
 * <cuda_major>.x toolkit.  0, or -1 with a message in err.  Call before
 * anything else from the engine (the module delay-loads it). */
int lt_engine_load(const char *engine, int cuda_major, char *err, size_t errlen);

#ifdef __cplusplus
}
#endif

#endif
