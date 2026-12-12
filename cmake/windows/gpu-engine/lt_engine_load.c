/* lt_engine_load.c -- load a native-Windows GPU engine DLL, compiled into each
 * module that uses one (rampart-llamacpp_<flavor>.so, rampart-clip_<flavor>.so,
 * rampart-faiss_<flavor>.so).  The modules delay-load the engine, and call
 * lt_engine_load() first thing in duk_open_module(): once the engine is loaded
 * by name, the delay-load binding finds it.
 *
 * The engine needs its CUDA's runtime DLLs (cudart, cublas, cublasLt), which
 * come with the CUDA toolkit, not with the driver -- and several toolkits may
 * be installed, with only one on PATH.  So: the engine beside the module, with
 * the normal search (PATH included); else each installed toolkit of the right
 * major version, newest first, from the CUDA_PATH_V<major>_<minor> variables
 * its installer sets (bin, and bin\x64 where CUDA 13 keeps the DLLs).  Failing
 * that, a message saying what is missing -- instead of a require() that fails
 * with "the specified module could not be found". */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "lt_engine.h"

/* the directory this module was loaded from, with a trailing backslash */
static int module_dir(wchar_t *dir, size_t n)
{
    HMODULE self = NULL;
    DWORD len;
    wchar_t *slash;

    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR) (void *) &module_dir, &self))
        return 0;
    len = GetModuleFileNameW(self, dir, (DWORD) n);
    if (!len || len >= n) return 0;
    slash = wcsrchr(dir, L'\\');
    if (!slash) return 0;
    slash[1] = L'\0';
    return 1;
}

/* CUDA_PATH_V<major>_<minor> -> toolkit dirs, newest minor first */
typedef struct { int minor; wchar_t path[MAX_PATH]; } cuda_dir;

static int cuda_dir_cmp(const void *a, const void *b)
{
    return ((const cuda_dir *) b)->minor - ((const cuda_dir *) a)->minor;
}

static int cuda_dirs(int major, cuda_dir *out, int max)
{
    wchar_t *env = GetEnvironmentStringsW(), *e;
    wchar_t prefix[32];
    int n = 0;
    size_t pl;

    if (!env) return 0;
    swprintf(prefix, 32, L"CUDA_PATH_V%d_", major);
    pl = wcslen(prefix);
    for (e = env; *e && n < max; e += wcslen(e) + 1) {
        wchar_t *eq;
        if (_wcsnicmp(e, prefix, pl) != 0) continue;
        eq = wcschr(e, L'=');
        if (!eq || wcslen(eq + 1) >= MAX_PATH) continue;
        out[n].minor = _wtoi(e + pl);
        wcscpy(out[n].path, eq + 1);
        n++;
    }
    FreeEnvironmentStringsW(env);
    qsort(out, (size_t) n, sizeof *out, cuda_dir_cmp);
    return n;
}

int lt_engine_load(const char *engine, int cuda_major, char *err, size_t errlen)
{
    wchar_t dir[MAX_PATH], path[MAX_PATH], wname[128];
    cuda_dir dirs[16];
    int nd, i;
    DWORD first_err;

    if (!MultiByteToWideChar(CP_UTF8, 0, engine, -1, wname, 128)) {
        snprintf(err, errlen, "bad engine name '%s'", engine);
        return -1;
    }
    if (GetModuleHandleW(wname)) return 0;          /* another module loaded it */
    if (!module_dir(dir, MAX_PATH) || wcslen(dir) + wcslen(wname) >= MAX_PATH) {
        snprintf(err, errlen, "cannot locate this module's directory");
        return -1;
    }
    wcscpy(path, dir);
    wcscat(path, wname);

    /* 1: beside the module; its dependencies by the normal search (PATH too) */
    if (LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH)) return 0;
    first_err = GetLastError();
    if (first_err != ERROR_MOD_NOT_FOUND) {
        snprintf(err, errlen, "could not load %s (error %lu)", engine, (unsigned long) first_err);
        return -1;
    }

    /* 2: with an installed CUDA <major>.x toolkit's DLLs, newest first */
    nd = cuda_dirs(cuda_major, dirs, 16);
    for (i = 0; i < nd; i++) {
        wchar_t bin[MAX_PATH + 8], bin64[MAX_PATH + 16];
        DLL_DIRECTORY_COOKIE c1, c2;
        HMODULE h;

        swprintf(bin,   MAX_PATH + 8,  L"%ls\\bin", dirs[i].path);
        swprintf(bin64, MAX_PATH + 16, L"%ls\\bin\\x64", dirs[i].path);
        c1 = AddDllDirectory(bin);
        c2 = AddDllDirectory(bin64);
        h = LoadLibraryExW(path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                       LOAD_LIBRARY_SEARCH_DEFAULT_DIRS |
                                       LOAD_LIBRARY_SEARCH_USER_DIRS);
        if (c1) RemoveDllDirectory(c1);
        if (c2) RemoveDllDirectory(c2);
        if (h) return 0;
    }

    snprintf(err, errlen,
             "could not load %s: the CUDA %d.x runtime it needs (cudart, cublas) was not "
             "found.  Install the CUDA %d.x toolkit, or put the directory holding its "
             "DLLs on PATH.  (It also needs the Microsoft Visual C++ redistributable.)",
             engine, cuda_major, cuda_major);
    return -1;
}
