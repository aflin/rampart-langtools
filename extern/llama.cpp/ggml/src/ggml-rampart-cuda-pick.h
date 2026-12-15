/* ggml-rampart-cuda-pick.h -- rampart-langtools addition (not upstream llama.cpp).
 *
 * Which CUDA build of ggml to load.  rampart ships ONE rampart-llamacpp.so /
 * rampart-clip.so and ONE shared llama.cpp core (modules/llamacpp/), plus
 * optional per-CUDA-runtime backend directories beside it:
 *
 *     modules/llamacpp/        libllama, libggml-base, ..., libggml-cpu-<isa>.so, llama-server
 *     modules/llamacpp-cu13/   libggml-cuda.so + sm.list
 *     modules/llamacpp-cu12/   (may coexist)
 *     modules/llamacpp-cu11/
 *
 * The rule is rampart-onnx's (onnx_shim.cc, for modules/onnx-cuNN/): probe the
 * NVIDIA driver through libcuda.so.1 (driver API only -- no CUDA toolkit needed),
 * and try the newest CUDA runtime the driver supports whose sm.list holds this
 * GPU's exact compute capability.  A GPU whose architecture a build has no
 * native kernels for is NOT given that build: ggml's architecture-specific
 * kernels don't JIT across SM versions, so that would fail mid-graph.  No
 * candidate -> the caller stays on the CPU backend.
 *
 * Used by rampart-llamacpp / rampart-clip (lt_ggml_dl.h) and by llama-server
 * (ggml-backend-reg.cpp, ggml_backend_load_all_from_path), so the modules and a
 * plain command-line llama-server make the same choice.  Header-only, C and C++.
 * Windows: the same, with nvcuda.dll for the driver and ggml-cuda.dll for the backend,
 * whose CUDA runtime DLLs rp_cuda_preload() finds (callers load it through that).
 * Override: RAMPART_LLAMACPP_RUNTIME = cpu | cu11 | cu12 | cu13 | /abs/dir. */
#ifndef GGML_RAMPART_CUDA_PICK_H
#define GGML_RAMPART_CUDA_PICK_H

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <wchar.h>
#define RP_CUDA_LIBNAME "ggml-cuda.dll"
#else
#include <dlfcn.h>
#include <sys/stat.h>
#define RP_CUDA_LIBNAME "libggml-cuda.so"
#endif

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

typedef struct {
    int driver;     /* max CUDA version the driver supports, e.g. 12080, 13000; 0 = no driver */
    int ndev;       /* devices the driver reports (after cuInit) */
    int cc;         /* device 0's compute capability as maj*10+min (89, 121); -1 unknown */
} rp_cuda_probe_t;

/* The CUDA builds rampart ships, newest first, with the lowest driver each needs:
 * cu13 = CUDA 13.0; cu12 = CUDA 12.8 (its SASS needs a 12.8+ driver); cu11 = CUDA 11.8,
 * which runs on any 11.x driver (minor-version compatibility). */
static const struct { const char *name; int min_driver; } rp_cuda_builds[] = {
    { "cu13", 13000 }, { "cu12", 12080 }, { "cu11", 11000 },
};
#define RP_CUDA_NBUILDS ((int)(sizeof rp_cuda_builds / sizeof rp_cuda_builds[0]))

#ifdef _WIN32
/* Windows: paths are UTF-8 here (as ggml takes them), the file API wants UTF-16 */
static int rp_cuda_wpath(const char *p, wchar_t *w, int n) {
    return MultiByteToWideChar(CP_UTF8, 0, p, -1, w, n) > 0;
}
static int rp_cuda_exists(const char *p) {
    wchar_t w[PATH_MAX];
    return rp_cuda_wpath(p, w, PATH_MAX) && GetFileAttributesW(w) != INVALID_FILE_ATTRIBUTES;
}
static FILE *rp_cuda_fopen(const char *p) {
    wchar_t w[PATH_MAX];
    return rp_cuda_wpath(p, w, PATH_MAX) ? _wfopen(w, L"r") : NULL;
}
static int rp_cuda_isabs(const char *p) {
    return p[0] == '/' || p[0] == '\\' || (p[0] && p[1] == ':');
}
#else
static int rp_cuda_exists(const char *p) { struct stat st; return stat(p, &st) == 0; }
static FILE *rp_cuda_fopen(const char *p) { return fopen(p, "r"); }
static int rp_cuda_isabs(const char *p) { return p[0] == '/'; }
#endif

/* Probe the driver.  Returns 1 iff it initializes and reports >= 1 device.  Note
 * cuInit() initializes the CUDA driver in this process (fork-relevant) -- callers
 * do this lazily, at first GPU use, never at require()/startup. */
static int rp_cuda_probe(rp_cuda_probe_t *p) {
    p->driver = 0; p->ndev = 0; p->cc = -1;
#ifdef _WIN32
    /* nvcuda.dll: the driver's CUDA library, in System32 when a driver is installed */
    static HMODULE lib = NULL;
    if (!lib) lib = LoadLibraryExW(L"nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) return 0;
#define dlsym(l, s) ((void *) GetProcAddress((l), (s)))
#else
    static void *lib = NULL;
    if (!lib) lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return 0;
#endif
    int (*getver)(int *)          = (int (*)(int *)) dlsym(lib, "cuDriverGetVersion");
    int (*init)(unsigned)         = (int (*)(unsigned)) dlsym(lib, "cuInit");
    int (*count)(int *)           = (int (*)(int *)) dlsym(lib, "cuDeviceGetCount");
    int (*devget)(int *, int)     = (int (*)(int *, int)) dlsym(lib, "cuDeviceGet");
    int (*attr)(int *, int, int)  = (int (*)(int *, int, int)) dlsym(lib, "cuDeviceGetAttribute");
#ifdef _WIN32
#undef dlsym
#endif
    if (!getver || getver(&p->driver) != 0) { p->driver = 0; return 0; }
    /* a driver LIBRARY alone (no GPU, no kernel module) must not count */
    if (!init || !count || init(0) != 0 || count(&p->ndev) != 0 || p->ndev <= 0) { p->ndev = 0; return 0; }
    int dev = 0, maj = 0, mn = 0;
    if (devget && attr && devget(&dev, 0) == 0 &&
        attr(&maj, /*CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR*/ 75, dev) == 0 &&
        attr(&mn,  /*CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR*/ 76, dev) == 0)
        p->cc = maj * 10 + mn;
    return 1;
}

/* does dir/sm.list contain cc exactly?  1 yes, 0 no, -1 no list */
static int rp_cuda_smlist_has(const char *dir, int cc) {
    char path[PATH_MAX];
    if (snprintf(path, sizeof path, "%s/sm.list", dir) >= (int) sizeof path) return -1;
    FILE *f = rp_cuda_fopen(path);
    if (!f) return -1;
    int v, found = 0;
    while (fscanf(f, "%d", &v) == 1) if (v == cc) { found = 1; break; }
    fclose(f);
    return found;
}

/* Candidate backend directories "<base>/<prefix>-cuNN", best first: present
 * (has libggml-cuda.so), driver-compatible, and either listing this GPU in
 * sm.list or (no sm.list) unknown.  With RAMPART_LLAMACPP_RUNTIME set, just that
 * one ("cpu" -> none).  Returns the count; `why` gets a one-line explanation. */
static int rp_cuda_candidates(const char *base, const char *prefix,
                              char out[][PATH_MAX], int max, char *why, size_t whyn) {
    int n = 0;
    /* field widths below are bounded (base %.3900s etc.) so gcc can prove no truncation:
       a real module path is nowhere near PATH_MAX */
    char dir[PATH_MAX], lib[PATH_MAX + 32];
    if (why && whyn) why[0] = '\0';
    const char *ov = getenv("RAMPART_LLAMACPP_RUNTIME");
    if (ov && *ov) {
        if (!strcmp(ov, "cpu")) {
            if (why) snprintf(why, whyn, "RAMPART_LLAMACPP_RUNTIME=cpu");
            return 0;
        }
        if (rp_cuda_isabs(ov)) snprintf(dir, sizeof dir, "%s", ov);
        else              snprintf(dir, sizeof dir, "%.3900s/%.64s-%.16s", base, prefix, ov);
        snprintf(lib, sizeof lib, "%s/" RP_CUDA_LIBNAME, dir);
        if (rp_cuda_exists(lib) && max > 0) { snprintf(out[n++], PATH_MAX, "%s", dir); }
        /* a diagnostic: fields bounded so it fits the callers' 256-byte buffers */
        else if (why) snprintf(why, whyn, "RAMPART_LLAMACPP_RUNTIME=%.32s: no %.180s", ov, lib);
        return n;
    }
    /* nothing installed -> don't even touch the driver */
    int any = 0;
    for (int i = 0; i < RP_CUDA_NBUILDS; i++) {
        snprintf(lib, sizeof lib, "%.3900s/%.64s-%.16s/" RP_CUDA_LIBNAME, base, prefix, rp_cuda_builds[i].name);
        if (rp_cuda_exists(lib)) { any = 1; break; }
    }
    if (!any) { if (why) snprintf(why, whyn, "no %s-cuNN/ backend installed", prefix); return 0; }
    rp_cuda_probe_t p;
    if (!rp_cuda_probe(&p)) {
        if (why) snprintf(why, whyn, p.driver ? "NVIDIA driver present but no usable GPU"
                                              : "no NVIDIA driver");
        return 0;
    }
    for (int i = 0; i < RP_CUDA_NBUILDS && n < max; i++) {
        snprintf(dir, sizeof dir, "%.3900s/%.64s-%.16s", base, prefix, rp_cuda_builds[i].name);
        snprintf(lib, sizeof lib, "%s/" RP_CUDA_LIBNAME, dir);
        if (!rp_cuda_exists(lib)) continue;
        if (p.driver < rp_cuda_builds[i].min_driver) continue;
        if (p.cc > 0 && rp_cuda_smlist_has(dir, p.cc) == 0) continue;
        snprintf(out[n++], PATH_MAX, "%s", dir);
    }
    if (!n && why)
        snprintf(why, whyn, "no installed CUDA backend fits driver CUDA %d.%d / GPU sm_%d",
                 p.driver / 1000, (p.driver % 1000) / 10, p.cc);
    return n;
}

#ifdef _WIN32
/* Windows: load <dir>/ggml-cuda.dll so that it finds the CUDA runtime it imports
 * (cudart64_NN.dll, cublas64_NN.dll, cublasLt64_NN.dll).  Those are not ours to
 * ship and Windows has no RPATH: they are found on PATH, or -- an installed
 * toolkit need not be on PATH -- in the directories the toolkit's installer
 * records as CUDA_PATH_V<major>_<minor> (bin, and bin\x64 from CUDA 13).  ggml
 * then loads the same path again and gets this module.  The caller frees the
 * returned handle after that (ggml holds its own reference).  NULL: not loadable. */
static HMODULE rp_cuda_preload(const char *dir) {
    char lib[PATH_MAX];
    wchar_t w[PATH_MAX], *env, *e;
    HMODULE h;
    if (snprintf(lib, sizeof lib, "%s/" RP_CUDA_LIBNAME, dir) >= (int) sizeof lib || !rp_cuda_wpath(lib, w, PATH_MAX))
        return NULL;
    for (e = w; *e; e++) if (*e == L'/') *e = L'\\';    /* LoadLibraryEx: backslashes */
    if ((h = LoadLibraryExW(w, NULL, LOAD_WITH_ALTERED_SEARCH_PATH)) != NULL) return h;
    if (GetLastError() != ERROR_MOD_NOT_FOUND || (env = GetEnvironmentStringsW()) == NULL) return NULL;
    for (e = env; *e && !h; e += wcslen(e) + 1) {
        wchar_t bin[PATH_MAX + 16], *eq;
        DLL_DIRECTORY_COOKIE c1, c2;
        if (_wcsnicmp(e, L"CUDA_PATH_V", 11) != 0 || (eq = wcschr(e, L'=')) == NULL || wcslen(eq + 1) >= PATH_MAX - 16)
            continue;
        wcscpy(bin, eq + 1); wcscat(bin, L"\\bin");
        c1 = AddDllDirectory(bin);
        wcscat(bin, L"\\x64");
        c2 = AddDllDirectory(bin);
        h = LoadLibraryExW(w, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS |
                                    LOAD_LIBRARY_SEARCH_USER_DIRS);
        if (c1) RemoveDllDirectory(c1);
        if (c2) RemoveDllDirectory(c2);
    }
    FreeEnvironmentStringsW(env);
    return h;
}
#endif

#endif /* GGML_RAMPART_CUDA_PICK_H */
