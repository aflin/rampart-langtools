/* lt_engine.cc -- hooks and CUDA queries of a native-Windows GPU engine DLL
 * (see lt_engine.h).  Built with MSVC and the CUDA runtime headers. */
#include "lt_engine.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <cuda_runtime.h>

static void (*g_lt_warn)(const char *)   = nullptr;
static void (*g_clip_warn)(const char *) = nullptr;
static int  (*g_thread_num)(void)        = nullptr;

extern "C" {

void lt_engine_set_lt_warn(void (*fn)(const char *))   { g_lt_warn = fn; }
void lt_engine_set_clip_warn(void (*fn)(const char *)) { g_clip_warn = fn; }
void lt_engine_set_thread_num(int (*fn)(void))         { g_thread_num = fn; }

/* the shims' callbacks (llama_gen_shim.h, clip_shim.h; rampart's get_thread_num) */
static void forward(void (*fn)(const char *), const char *fmt, va_list ap)
{
    char buf[2048];
    vsnprintf(buf, sizeof buf, fmt, ap);
    if (fn) fn(buf);
    else    fputs(buf, stderr);
}
void lt_warn(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    forward(g_lt_warn, fmt, ap);
    va_end(ap);
}
void clip_warn(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    forward(g_clip_warn, fmt, ap);
    va_end(ap);
}
int get_thread_num(void)
{
    return g_thread_num ? g_thread_num() : 0;
}

/* CUDA runtime queries */
int lt_cuda_get_device_count(int *n)
{
    return (int) cudaGetDeviceCount(n);
}
int lt_cuda_get_device_props(int device, char *name, size_t namelen, int *major, int *minor)
{
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, device);
    if (e != cudaSuccess) return (int) e;
    if (name && namelen) {
        strncpy(name, p.name, namelen - 1);
        name[namelen - 1] = '\0';
    }
    if (major) *major = p.major;
    if (minor) *minor = p.minor;
    return 0;
}
int lt_cuda_driver_version(int *v)
{
    return (int) cudaDriverGetVersion(v);
}
const char *lt_cuda_error_string(int err)
{
    return cudaGetErrorString((cudaError_t) err);
}
int lt_cuda_runtime_version(void)
{
    return CUDART_VERSION;
}

}  /* extern "C" */
