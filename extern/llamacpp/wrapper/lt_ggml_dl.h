/* lt_ggml_dl.h -- load the dlopen'd ggml backends (LT_SHARED_GGML builds).
 *
 * With LT_SHARED_GGML (extern/extern.cmake) llama.cpp is built as shared libraries
 * and ggml links NO backend: the CPU ISA tiers (libggml-cpu-<isa>.so) and the GPU
 * backend (libggml-cuda.so) are dlopen'd at runtime from modules/llamacpp-<variant>/
 * beside this module -- the same directory the module's RPATH finds libggml.so in.
 * Until they are loaded ggml has no devices at all, so lt_ggml_dl_load() must run
 * before the first thing that asks ggml for one: a model load, a device query.
 *
 * It is called lazily from those places, NOT at require(): registering the CUDA
 * backend initializes the CUDA runtime, and require() must stay fork-safe (a process
 * may require, then fork, then use the GPU in the child).  This is the same point at
 * which the static build's registry first touched CUDA.
 *
 * rampart-llamacpp and rampart-clip share one libggml (one registry), so whichever
 * module gets there first loads the backends for both; the other finds the CPU
 * backend registered and does nothing.  The directory is found like onnx_shim.cc
 * finds onnx-cuNN/: dladdr on a symbol of this module.
 *
 * Header-only and static, so each module carries its own copy (modules are linked
 * -Bsymbolic and rampart dlopens them RTLD_GLOBAL).  In a static build it is a no-op. */
#ifndef LT_GGML_DL_H
#define LT_GGML_DL_H

#ifdef LT_GGML_DL
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml-backend.h"

#ifndef LT_GGML_DIR_NAME
#error "LT_GGML_DIR_NAME (the modules/ subdirectory holding the shared llama.cpp) is not set"
#endif

static void lt_ggml_dl_load_once(void) {
    Dl_info di;
    char dir[4096];
    const char *slash;

    if (ggml_backend_reg_by_name("CPU"))     /* the other module already loaded them */
        return;
    if (dladdr((void *)&lt_ggml_dl_load_once, &di) && di.dli_fname &&
        (slash = strrchr(di.dli_fname, '/')) != NULL)
        snprintf(dir, sizeof dir, "%.*s/%s", (int)(slash - di.dli_fname), di.dli_fname, LT_GGML_DIR_NAME);
    else
        snprintf(dir, sizeof dir, "./%s", LT_GGML_DIR_NAME);
    ggml_backend_load_all_from_path(dir);
    if (!ggml_backend_reg_by_name("CPU"))
        fprintf(stderr, "rampart-langtools: no ggml CPU backend found in %s -- the "
                        "llama.cpp library directory is missing or incomplete\n", dir);
}

/* Called from each module's duk_open_module (require time).  ggml's
 * ggml_backend_load_all_from_path() also dlopens the file named by GGML_BACKEND_PATH,
 * so a value left by some other llama.cpp setup would load THAT build's backend into
 * rampart, against our libggml-base.  Remove it before anything can load backends.
 * Done at require() rather than at the lazy load: that runs on whatever thread first
 * embeds, and unsetenv() is not safe against concurrent getenv() in other threads.
 * It also drops the variable for processes rampart starts (e.g. llama-server). */
static __attribute__((unused)) void lt_ggml_dl_scrub_env(void) {
    static int done = 0;
    if (!done) { done = 1; unsetenv("GGML_BACKEND_PATH"); }
}

static __attribute__((unused)) void lt_ggml_dl_load(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, lt_ggml_dl_load_once);
}
#else
static inline void lt_ggml_dl_load(void) { }
static inline void lt_ggml_dl_scrub_env(void) { }
#endif

#endif
