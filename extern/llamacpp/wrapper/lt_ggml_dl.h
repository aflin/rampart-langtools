/* lt_ggml_dl.h -- load the dlopen'd ggml backends (LT_SHARED_GGML builds).
 *
 * With LT_SHARED_GGML (extern/extern.cmake) llama.cpp is built as shared libraries
 * and ggml links NO backend.  ONE rampart-llamacpp.so / rampart-clip.so serve CPU
 * and every CUDA runtime:
 *
 *     modules/llamacpp/        the shared core + CPU ISA tiers (libggml-cpu-<isa>.so)
 *     modules/llamacpp-cuNN/   libggml-cuda.so + sm.list, one dir per CUDA runtime
 *
 * Until backends are loaded ggml has no devices at all, so lt_ggml_dl_load() must
 * run before the first thing that asks ggml for one: a model load, a device query.
 * It picks the CUDA backend with ggml-rampart-cuda-pick.h -- the same driver +
 * sm.list rule rampart-onnx uses for onnx-cuNN/, shared with llama-server -- and
 * then loads the best CPU tier from the core dir.
 *
 * It is called lazily from those places, NOT at require(): probing the driver
 * (cuInit) and registering the CUDA backend initialize CUDA, and require() must stay
 * fork-safe (a process may require, then fork, then use the GPU in the child).  This
 * is the same point at which the static build's registry first touched CUDA.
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
#include "../../llama.cpp/ggml/src/ggml-rampart-cuda-pick.h"

#ifndef LT_GGML_DIR_NAME
#error "LT_GGML_DIR_NAME (the modules/ subdirectory holding the shared llama.cpp) is not set"
#endif

/* what was loaded, for diagnostics ("cu13 (.../llamacpp-cu13)" or "CPU (reason)") */
static __attribute__((unused)) char lt_ggml_dl_desc[PATH_MAX + 160] = "";

static void lt_ggml_dl_load_once(void) {
    Dl_info di;
    char moddir[PATH_MAX], core[PATH_MAX + 64], lib[PATH_MAX + 32], why[256];
    char cand[RP_CUDA_NBUILDS][PATH_MAX];
    const char *slash;

    if (ggml_backend_reg_by_name("CPU"))     /* the other module already loaded them */
        return;
    if (dladdr((void *)&lt_ggml_dl_load_once, &di) && di.dli_fname &&
        (slash = strrchr(di.dli_fname, '/')) != NULL)
        snprintf(moddir, sizeof moddir, "%.*s", (int)(slash - di.dli_fname), di.dli_fname);
    else
        snprintf(moddir, sizeof moddir, ".");
    snprintf(core, sizeof core, "%s/%s", moddir, LT_GGML_DIR_NAME);

    /* GPU first (its devices then register ahead of the CPU, as in the static
     * build).  A candidate that fails to load, or loads but finds no device, is
     * unloaded and the next one tried. */
    int n = rp_cuda_candidates(moddir, LT_GGML_DIR_NAME, cand, RP_CUDA_NBUILDS, why, sizeof why);
    for (int i = 0; i < n; i++) {
        snprintf(lib, sizeof lib, "%s/libggml-cuda.so", cand[i]);
        ggml_backend_reg_t reg = ggml_backend_load(lib);
        if (reg && ggml_backend_reg_dev_count(reg) > 0) {
            snprintf(lt_ggml_dl_desc, sizeof lt_ggml_dl_desc, "%s", cand[i]);
            break;
        }
        if (reg) ggml_backend_unload(reg);
        snprintf(why, sizeof why, "%s did not load or found no device", cand[i]);
    }
    if (!lt_ggml_dl_desc[0])
        snprintf(lt_ggml_dl_desc, sizeof lt_ggml_dl_desc, "CPU (%s)", why[0] ? why : "no GPU backend");

    /* CPU: the best ISA tier from the core dir (the core holds no GPU backend) */
    ggml_backend_load_all_from_path(core);
    if (!ggml_backend_reg_by_name("CPU"))
        fprintf(stderr, "rampart-langtools: no ggml CPU backend found in %s -- the "
                        "llama.cpp library directory is missing or incomplete\n", core);
    if (getenv("RAMPART_LLAMACPP_DEBUG"))
        fprintf(stderr, "rampart-langtools: ggml backends: %s\n", lt_ggml_dl_desc);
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
