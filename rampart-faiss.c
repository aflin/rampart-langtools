#ifndef LANGTOOLS_MAIN_INCLUDE

#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <llama.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/errno.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "rampart-langtools.h"
#include "rampart.h"

/* this module's version; bump it when the module changes (see rampart.h) */
RP_MODULE_VERSION("0.8.0");
#include <c_api/AutoTune_c.h>
#include <c_api/Clustering_c.h>
#include <c_api/IndexBinaryIVF_c.h>
#include <c_api/IndexBinary_c.h>
#include <c_api/IndexFlat_c.h>
#include <c_api/IndexIVFFlat_c.h>
#include <c_api/IndexIVF_c.h>
#include <c_api/IndexLSH_c.h>
#include <c_api/IndexPreTransform_c.h>
#include <c_api/IndexReplicas_c.h>
#include <c_api/IndexScalarQuantizer_c.h>
#include <c_api/IndexShards_c.h>
#include <c_api/Index_c.h>
#include <c_api/MetaIndexes_c.h>
#include <c_api/VectorTransform_c.h>
#include <c_api/clone_index_c.h>
#include <c_api/error_c.h>
#include <c_api/index_factory_c.h>
#include <c_api/index_io_c.h>

#endif

// --- CUDA availability check ---
#if ( defined(LT_ENABLE_GPU) && !defined(__APPLE__) )
#define FAISS_GPU_AVAILABLE 1
#include <c_api/gpu/GpuClonerOptions_c.h>
#include <c_api/gpu/GpuIndex_c.h>
#include <c_api/gpu/GpuResources_c.h>
#include <c_api/gpu/StandardGpuResources_c.h>
#include <c_api/gpu/GpuAutoTune_c.h>
#include <c_api/gpu/DeviceUtils_c.h>   /* faiss_get_num_gpus (rp_fgpu_*) */
#ifdef _WIN32
/* native-Windows GPU flavor: faiss is in an engine DLL built with MSVC
   (cmake/windows/gpu-engine), delay-loaded -- see duk_open_module */
#include "lt_engine.h"

/* ... which opens index files with MSVC's C runtime: hand it each path as
   rampart's own file functions see it ("/tmp" mapped, in the ANSI code page
   that runtime's fopen takes) */
static int lt_write_index_fname(const FaissIndex *idx, const char *fname)
{
    char *p = rpc_ansi_path(fname);
    int rc = faiss_write_index_fname(idx, p ? p : fname);
    free(p);
    return rc;
}
static int lt_read_index_fname(const char *fname, int flags, FaissIndex **out)
{
    char *p = rpc_ansi_path(fname);
    int rc = faiss_read_index_fname(p ? p : fname, flags, out);
    free(p);
    return rc;
}
#define faiss_write_index_fname lt_write_index_fname
#define faiss_read_index_fname  lt_read_index_fname
#endif
#endif


/* **************************************************
           FAISS
   ************************************************** */

/* faiss_get_last_error() hands back the raw C++ exception text, e.g.

     Error in virtual void faiss::Index::add_with_ids(faiss::idx_t, const
     float*, const faiss::idx_t*) at /path/to/faiss/Index.cpp:45:
     add_with_ids not implemented for this type of index

   -- a mangled signature and a build-machine path, neither of which helps a
   script author or is stable across faiss versions.  Translate the two cases
   a caller can actually provoke into advice, and otherwise strip the
   "Error in <signature> at <file>:<line>: " prefix. */
static const char *_faiss_add_err(const char *raw)
{
    const char *p;

    if (!raw || !*raw)
        return "faiss_Index_add failed";

    if (strstr(raw, "add_with_ids not implemented"))
        return "this index type has no id map, so an explicit id cannot be "
               "used.  Pass -1 to have a sequential id assigned, or create "
               "the index with an \"IDMap,\" or \"IDMap2,\" factory prefix";

    if (strstr(raw, "add does not make sense with IndexIDMap"))
        return "this index has an id map and so requires an explicit id.  "
               "Pass an id rather than -1";

    p = strstr(raw, ".cpp:");
    if (p && (p = strstr(p, ": ")) != NULL)
        return p + 2;

    return raw;
}

static idx_t _add_one(FaissIndex *idx, idx_t id, float *v, size_t sz, const char **err)
{
    int rc;

    if (!idx || !v)
    {
        if (err)
            *err = "Null index or vector pointer";
        return -1;
    }

    int size = faiss_Index_d(idx) * sizeof(float);
    if (size != sz)
    {
        if (err)
            *err = "Vector dimension does not match index dimension";
        return -1;
    }

    if(id < 0 )
    {
        rc = faiss_Index_add(idx, 1, v);
        /* sequential ids are 0-based: the vector just added is ntotal-1 */
        id = faiss_Index_ntotal(idx) - 1;
    }
    else
        rc = faiss_Index_add_with_ids(idx, 1, v, &id);

    if (rc != 0)
    {
        if (err)
            *err = _faiss_add_err(faiss_get_last_error());
        return -1;
    }

    if (err)
        *err = NULL;

    return id;
}

static duk_ret_t add_fp32(duk_context *ctx)
{
    duk_size_t sz;
    idx_t id;
    const char *err = NULL;
    double count = 0;
    FaissIndex *idx = NULL;
    float *v=NULL;
    
    if(duk_is_string(ctx, 0))
    {
        char *endptr;
        const char *str = duk_get_string(ctx, 0);

        errno = 0;
        unsigned long long val = strtoull(str, &endptr, 10);

        if (errno == ERANGE) {
            RP_THROW(ctx, "addFp32 - First argument is out of range for a 64 bit number");
        }
        if (endptr == str || *endptr != '\0') {
            RP_THROW(ctx, "addFp32 - First argument (id) must be a Number or String representation of a 64 bit value");
        }

        id = (idx_t) val;

    }
    else
    {
        // idx_t is int64_t, but let's do it right:
        double d = REQUIRE_NUMBER(ctx, 0, "addFp32 requires an integer (id|-1) as its first argument");
        id = (idx_t) d;
    }

    v = REQUIRE_BUFFER_DATA(ctx, 1, &sz, "addFp32 requires a buffer as its second argument");

    duk_push_this(ctx);
    duk_get_prop_string(ctx, -1, "settings");

    duk_push_this(ctx);

    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("faissIdx"));
    idx = duk_get_pointer(ctx, -1);
    duk_pop(ctx);

    if (!idx)
        RP_THROW(ctx, "faiss.addFp32 - Internal error getting index handle");


    err = NULL;
    id = _add_one(idx, id, v, sz, &err);

    if (id == -1)
        RP_THROW(ctx, "addFp32 - %s", err);

    count = (double)faiss_Index_ntotal(idx);

    duk_get_prop_string(ctx, -1, "settings");
    duk_push_number(ctx, count);
    duk_rp_put_prop_string_ro(ctx, -2, "count");

    duk_push_number(ctx, (double)id);

    return 1;

}

static duk_ret_t add_fp16(duk_context *ctx)
{
    duk_size_t sz;
    idx_t id;
    const char *err = NULL;
    double count = 0;
    FaissIndex *idx = NULL;
    const uint16_t *v16;
    float *v=NULL;

    if(duk_is_string(ctx, 0))
    {
        char *endptr;
        const char *str = duk_get_string(ctx, 0);
        errno = 0;
        unsigned long long val = strtoull(str, &endptr, 10);

        if (errno == ERANGE) {
            RP_THROW(ctx, "addFp16 - First argument is out of range for a 64 bit number");
        }
        if (endptr == str || *endptr != '\0') {
            RP_THROW(ctx, "addFp16 - First argument (id) must be a Number or String representation of a 64 bit value");
        }

        id = (idx_t) val;

    }
    else
    {
        double d = REQUIRE_NUMBER(ctx, 0, "addFp16 requires a positive integer (id) as its first argument");
        id = (idx_t) d;
    }

    v16 = REQUIRE_BUFFER_DATA(ctx, 1, &sz, "addFp16 requires a buffer as its second argument");

    duk_push_this(ctx);

    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("faissIdx"));
    idx = duk_get_pointer(ctx, -1);
    duk_pop(ctx);

    if (!idx)
        RP_THROW(ctx, "faiss.addFp16 - Internal error getting index handle");

    size_t dim = (size_t)sz/2;
    REMALLOC(v, sizeof(float) * dim);
    rpvec_f16_to_f32(v16, v, dim);

    id = _add_one(idx, id, v, sz*2, &err);
    if (id == -1)
    {
        free(v);
        RP_THROW(ctx, "faiss.addFp16 - %s", err);
    }

    count = (double)faiss_Index_ntotal(idx);
    duk_get_prop_string(ctx, -1, "settings");
    duk_push_number(ctx, count);
    duk_rp_put_prop_string_ro(ctx, -2, "count");

    duk_push_number(ctx, (double)id);

    free(v);

    return 1;
}

/* Search top-k with optional IVF/HNSW parameters.
 * - If nprobe > 0, uses IVF search params.
 * - Else if efSearch > 0, uses HNSW search params.
 * - Else uses default index settings.
 *
 * Returns malloc'ed array of k labels (idx_t) on success; caller must free().
 * On error returns NULL and sets *err to faiss_get_last_error() or a static message.
 */
static idx_t *faiss_search_topk_ids_params(FaissIndex *idx, const float *q, /* query vector */
                                           idx_t k,                         /* desired number of res */
                                           int nprobe,                      /* set >0 for IVF */
                                           float **Dret,                    /* if not null, set distances to this */
                                           const char **err)
{
    if (err)
        *err = NULL;
    if (!idx || !q || k <= 0)
    {
        if (err)
            *err = "Invalid args: idx/q NULL or k <= 0";
        return NULL;
    }

    float *D = (float *)malloc((size_t)k * sizeof(float));
    idx_t *I = (idx_t *)malloc((size_t)k * sizeof(idx_t));

    if (!D || !I)
    {
        free(D);
        free(I);
        if (err)
            *err = "Out of memory";
        return NULL;
    }

    /* Build one search-params object if requested */
    const FaissSearchParameters *sp = NULL;
    FaissSearchParametersIVF *sp_ivf = NULL;

    int rc = 0;

    if (nprobe > 0)
    {
        if (faiss_SearchParametersIVF_new(&sp_ivf) == 0)
        {
            faiss_SearchParametersIVF_set_nprobe(sp_ivf, nprobe);
            sp = (const FaissSearchParameters *)sp_ivf;
        }
        else
        {
            free(D);
            free(I);
            if (err)
                *err = "Failed to set nprobe";
            return NULL;
        }
    }

    if (sp)
    {
        rc = faiss_Index_search_with_params(idx, 1, q, k, sp, D, I);
        /* If the params are incompatible with the index type, try plain search as a fallback */
        /* but maybe we want to report or fail ?? */
        if (rc != 0)
        {
            rc = faiss_Index_search(idx, 1, q, k, D, I);
        }
    }
    else
    {
        rc = faiss_Index_search(idx, 1, q, k, D, I);
    }

    /* free params objects (they are independent of the search results) */
    if (sp_ivf)
        faiss_SearchParametersIVF_free(sp_ivf);

    if (rc != 0)
    {
        if (err)
            *err = faiss_get_last_error();
        free(D);
        free(I);
        return NULL;
    }

    if (Dret)
        *Dret = D;
    else
        free(D);

    return I;
}

static void do_search_(duk_context *ctx, const float *v, size_t dim, int is16)
{
    duk_uarridx_t aidx = 0;
    idx_t i = 0, k = 10, np=0;
    const char *fname = "searchFp32";

    if (is16)
        fname = "searchFp16";

    if (!duk_is_undefined(ctx, 1))
        k = (idx_t)REQUIRE_UINT(ctx, 1, "%s requires a positive integer (nResults) as its second argument", fname);

    if (!duk_is_undefined(ctx, 2))
        np = (idx_t)REQUIRE_UINT(ctx, 2, "%s requires a positive integer (nProbe for IVF) as its third argument", fname);

    // this is still at -1
    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("faissIdx"));
    FaissIndex *idx = duk_get_pointer(ctx, -1);

    const char *err = NULL;
    float *distances = NULL;

    idx_t *ids = faiss_search_topk_ids_params(idx, v, k, np, &distances, &err);

    if (err)
        RP_THROW(ctx, "%s - Error: %s", fname, err);
    else if (!ids)
        RP_THROW(ctx, "%s - unknown error while searching index", fname);

    duk_push_array(ctx);
    for (; i < k; i++)
    {
        if (ids[i] == -1)
            break;

        duk_push_object(ctx);
        duk_push_number(ctx, (double)ids[i]);
        duk_put_prop_string(ctx, -2, "id");
        duk_push_number(ctx, (double)distances[i]);
        duk_put_prop_string(ctx, -2, "distance");

        duk_put_prop_index(ctx, -2, aidx++);
    }
    free(ids);
    if (distances)
        free(distances);
}

static duk_ret_t do_search_fp16(duk_context *ctx)
{
    duk_size_t sz;
    duk_size_t dim;
    const uint16_t *v16 = REQUIRE_BUFFER_DATA(ctx, 0, &sz, "addFp16 requires a buffer as its first argument");
    float *v = NULL;

    duk_push_this(ctx);
    duk_get_prop_string(ctx, -1, "settings");
    duk_get_prop_string(ctx, -1, "dimension");
    dim = (duk_size_t)duk_get_int(ctx, -1);
    duk_pop_2(ctx);

    if (sz / 2 != dim)
        RP_THROW(ctx, "searchFp16 - buffer is %lu long, should be %lu (2 * %lu dimensions)", sz, dim * 2, dim);

    REMALLOC(v, sizeof(float) * dim);
    rpvec_f16_to_f32(v16, v, dim);

    do_search_(ctx, v, dim, 1);

    free(v);

    return 1;
}

static duk_ret_t do_search_fp32(duk_context *ctx)
{
    duk_size_t sz;
    duk_size_t dim;
    const float *v = REQUIRE_BUFFER_DATA(ctx, 0, &sz, "searchFp32 requires a buffer as its first argument");

    duk_push_this(ctx);
    duk_get_prop_string(ctx, -1, "settings");
    duk_get_prop_string(ctx, -1, "dimension");
    dim = (duk_size_t)duk_get_int(ctx, -1);
    duk_pop_2(ctx);

    if (sz / 4 != dim)
        RP_THROW(ctx, "searchFp32 - buffer is %lu long, should be %lu (4 * %lu dimensions)", sz, dim * 4, dim);

    do_search_(ctx, v, dim, 0);

    return 1;
}

static duk_ret_t save_index(duk_context *ctx)
{
    const char *fname = REQUIRE_STRING(ctx, 0, "faiss.save - argument must be a filename");
    FaissIndex *idx = NULL;
    int rc=1;

    duk_push_this(ctx);

#ifdef FAISS_GPU_AVAILABLE
    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("isGpu"));
    int is_gpu = duk_get_boolean_default(ctx, -1, 0);
    duk_pop(ctx);

    if( is_gpu ) //it's on the gpu, move back to save
    {
        FaissIndex *gpu_idx = NULL;
        duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("faissIdx"));
        gpu_idx = duk_get_pointer(ctx, -1);
        duk_pop(ctx);
        rc = faiss_index_gpu_to_cpu(gpu_idx, &idx);
        if(rc == 0 && idx)
        {
            rc = faiss_write_index_fname(idx, fname);
            faiss_Index_free(idx);
        }
        else if (rc == 0) // no error reported but no cpu index produced
            rc = 1;
    }
    else
#endif
    {
        duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("faissIdx"));
        idx = duk_get_pointer(ctx, -1);
        duk_pop(ctx);
        rc = faiss_write_index_fname(idx, fname);
    }

    if (rc)
        RP_THROW(ctx, "Failed to save file - %s", faiss_get_last_error());

    return 0;
}

/* training */
int write_vector_to_file(FILE *fh, const float *vec, int dim)
{
    if (!fh || !vec || dim <= 0)
    {
        errno = EINVAL;
        return -1;
    }

    size_t nw = fwrite(vec, sizeof(float), (size_t)dim, fh);
    if (nw != (size_t)dim)
    {
        return -1; /* errno is set by fwrite */
    }
    return 0;
}

static duk_ret_t add_trainvec_fp32(duk_context *ctx)
{
    duk_size_t sz;
    duk_size_t dim;
    FILE *fh = NULL;
    float *v = REQUIRE_BUFFER_DATA(ctx, 0, &sz, "addTrainingFp32 requires a Buffer as an argument");

    duk_push_this(ctx);
    duk_get_prop_string(ctx, -1, "settings");
    duk_get_prop_string(ctx, -1, "dimension");
    dim = (duk_size_t)duk_get_int(ctx, -1);
    duk_pop_2(ctx);

    if (sz / 4 != dim)
        RP_THROW(ctx, "addFp32 - buffer is %lu long, should be %lu (4 * %lu dimensions)", sz, dim * 4, dim);

    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("fh"));
    fh = duk_get_pointer(ctx, -1);
    duk_pop(ctx);

    if (!fh)
        RP_THROW(ctx, "addTrainingFp32 - Internal error getting file handle");

    if (write_vector_to_file(fh, v, dim) == -1)
        RP_THROW(ctx, "addTrainingFp32 - error writing to tmpfile - %s", strerror(errno));

    return 0;
}

static duk_ret_t add_trainvec_fp16(duk_context *ctx)
{
    duk_size_t sz;
    duk_size_t dim;
    const uint16_t *v16 = REQUIRE_BUFFER_DATA(ctx, 0, &sz, "addTrainingFp16 requires a Buffer as an argument");
    FILE *fh;
    float *v = NULL;

    duk_push_this(ctx);
    duk_get_prop_string(ctx, -1, "settings");
    duk_get_prop_string(ctx, -1, "dimension");
    dim = (duk_size_t)duk_get_int(ctx, -1);
    duk_pop_2(ctx);

    if (sz / 2 != dim)
        RP_THROW(ctx, "addTrainingFp16 - buffer is %lu long, should be %lu (2 * %lu dimensions)", sz, dim * 2, dim);

    REMALLOC(v, sizeof(float) * dim);
    rpvec_f16_to_f32(v16, v, dim);

    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("fh"));
    fh = duk_get_pointer(ctx, -1);
    duk_pop(ctx);

    if (!fh)
        RP_THROW(ctx, "addTrainingFp16 - Internal error getting file handle");

    if (write_vector_to_file(fh, v, dim) == -1)
        RP_THROW(ctx, "addTrainingFp16 - error writing to file - %s", strerror(errno));

    free(v);

    return 0;
}

int close_and_unlink(FILE *fh, const char *path, const char **err)
{
    if (err)
        *err = NULL;

    if (fh)
    {
        if (fclose(fh) != 0)
        {
            if (err)
                *err = strerror(errno);
            return -1;
        }
    }
    if (path)
    {
        if (unlink(path) != 0)
        {
            if (err)
                *err = strerror(errno);
            return -1;
        }
    }
    return 0;
}
#define RP_THROW_AND_CLOSE(ctx, fh, path, ...)                                                                         \
    do                                                                                                                 \
    {                                                                                                                  \
        const char *__err;                                                                                             \
        if (close_and_unlink(fh, path, &__err))                                                                        \
        {                                                                                                              \
            char tothrow[2048];                                                                                        \
            snprintf(tothrow, 2048, __VA_ARGS__);                                                                      \
            duk_push_error_object(ctx, DUK_ERR_ERROR, "%s - Error closing file: %s", tothrow, __err);             \
        }                                                                                                              \
        else                                                                                                           \
            duk_push_error_object(ctx, DUK_ERR_ERROR, __VA_ARGS__);                                                    \
        (void)duk_throw(ctx);                                                                                          \
    } while (0)

/* this.errMsg: warnings + non-fatal errors, mirroring rampart-sql's
 * rp_log_copy_to_errMsg (and rampart-onnx / rampart-llamacpp).  Failures throw;
 * warnings land here; nothing is written to stdout/stderr. */
static void faiss_errmsg_append(duk_context *ctx, const char *msg)
{
    duk_push_this(ctx);
    if (!duk_is_object(ctx, -1)) { duk_pop(ctx); return; }
    if (duk_get_prop_string(ctx, -1, "errMsg"))
    {
        const char *s = duk_get_string(ctx, -1);
        if (s && *s) duk_push_sprintf(ctx, "%s\n%s", s, msg);
        else         duk_push_string(ctx, msg);
        duk_remove(ctx, -2);
    }
    else
    {
        duk_pop(ctx);
        duk_push_string(ctx, msg);
    }
    duk_put_prop_string(ctx, -2, "errMsg");
    duk_pop(ctx);
}

static void faiss_errmsg_clear(duk_context *ctx)
{
    duk_push_this(ctx);
    if (duk_is_object(ctx, -1)) duk_del_prop_string(ctx, -1, "errMsg");
    duk_pop(ctx);
}

static duk_ret_t dotrain(duk_context *ctx)
{
    duk_size_t dim;
    idx_t nrows;
    int fd;
    FILE *fh;

    faiss_errmsg_clear(ctx);   /* errMsg reflects THIS call */

    //const char *filename;

    duk_push_this(ctx);
    /*
    duk_get_prop_string(ctx, -1, "trainFile");
    filename = duk_get_string(ctx, -1);
    duk_pop(ctx);
    */

    duk_get_prop_string(ctx, -1, "settings");
    duk_get_prop_string(ctx, -1, "dimension");
    dim = (duk_size_t)duk_get_int(ctx, -1);
    duk_pop_2(ctx);

    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("fh"));
    fh = duk_get_pointer(ctx, -1);
    duk_pop(ctx);

    if (!fh)
        RP_THROW(ctx, "faiss.train - Internal error getting file handle");

    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("faissIdx"));
    FaissIndex *idx = duk_get_pointer(ctx, -1);
    duk_pop(ctx);

    if (!idx)
        RP_THROW(ctx, "faiss.train - Internal error getting index handle");

    fflush(fh);

    fd = fileno(fh);
    if (fd < 0)
    {
        RP_THROW(ctx, "faiss.train - Error :%s", strerror(errno));
    }

    struct stat st;
    if (fstat(fd, &st) != 0)
    {
        RP_THROW(ctx, "faiss.train - Internal error - cannot stat training file");
    }

    if( st.st_size % ((off_t)dim * sizeof(float)) )
    {
        RP_THROW(ctx, "faiss.train - Training file is not expected size ( size(%lu) % (dim * 4) != 0)", st.st_size);
    }
    nrows = (idx_t)(st.st_size / ((off_t)dim * sizeof(float)));

    if (!nrows)
    {
        RP_THROW(ctx, "faiss.train - no vectors have been added yet");
    }

    void *addr = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED)
    {
        RP_THROW(ctx, "faiss.train - Internal error - cannot load training file - %s",
                           strerror(errno));
    }

    /* optional: advise the kernel about our access pattern */
    // posix_madvise(addr, need_bytes, POSIX_MADV_SEQUENTIAL);

    int rc = faiss_Index_train(idx, nrows, (const float *)addr);

    if (rc != 0)
    {
        const char *err = faiss_get_last_error();
        munmap(addr, st.st_size);
        RP_THROW(ctx, "faiss.train - training failed: %s", err);
    }

    if (munmap(addr, st.st_size) != 0)
    {
        /* training SUCCEEDED -- this is a warning, not a failure, so it must not
         * throw; it goes to this.errMsg rather than stderr. */
        char wbuf[512];
        snprintf(wbuf, sizeof wbuf,
                 "faiss.train - training completed, but internal error in munmap: %s",
                 strerror(errno));
        faiss_errmsg_append(ctx, wbuf);
        return 0;
    }

    return 0;
}

/* close the trainer's filehandle.  As a finalizer the trainer object is the
   argument at the top of the stack.  Copies on other threads share the FILE*,
   so only the copy on the thread+process that created it closes.  The training
   file itself is intentionally NOT unlinked (it may be reused/reloaded). */
static duk_ret_t trainer_free_(duk_context *ctx)
{
    int othr = -1, opid = -1;

    if (duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("trainerOriginThr")))
        othr = duk_get_int(ctx, -1);
    duk_pop(ctx);
    if (duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("trainerOriginPid")))
        opid = duk_get_int(ctx, -1);
    duk_pop(ctx);

    if (othr != get_thread_num() || opid != (int)getpid())
        return 0;

    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("fh"));
    FILE *fh = duk_get_pointer(ctx, -1);
    duk_pop(ctx);

    if (fh)
        fclose(fh);
    duk_push_pointer(ctx, NULL);
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("fh"));
    return 0;
}

static duk_ret_t new_trainer(duk_context *ctx)
{
    const char *trainpath = "/tmp";
    char trainfile[PATH_MAX];
    static int counter = 0; /* monotonically increasing */
    FILE *fh = NULL;
    struct stat st;

    if (!duk_is_undefined(ctx, 0))
        trainpath = REQUIRE_STRING(ctx, 0, "faiss.trainer - argument must be a String (directory path)");

    errno=0;
    if(stat(trainpath, &st) != 0)
    {
        fh = fopen(trainpath, "a+");
        if(!fh)
            RP_THROW(ctx, "faiss.trainer - can't open path '%s': %s", trainpath, strerror(errno));
        if(stat(trainpath, &st) != 0)
        {
            fclose(fh);
            RP_THROW(ctx, "faiss.trainer - error: stat path '%s': %s", trainpath, strerror(errno));
        }
        strncpy(trainfile, trainpath, PATH_MAX-1);
        trainfile[PATH_MAX-1] = '\0';
    }
    else
    {
        if (S_ISDIR(st.st_mode))
        {
            /* strip trailing slashes (except for root "/") */
            size_t tlen = strlen(trainpath);
            while (tlen > 1 && trainpath[tlen - 1] == '/')
                tlen--;

            /* build filename: <trainpath>/faisstrainingdata.<counter>.<pid> */
            pid_t pid = getpid();
            int ctr = __atomic_fetch_add(&counter, 1, __ATOMIC_SEQ_CST);
            int n = snprintf(trainfile, PATH_MAX, "%.*s/faisstrainingdata.%d.%ld", (int)tlen, trainpath, ctr, (long)pid);

            if (n < 0 || n >= PATH_MAX)
                RP_THROW(ctx, "faiss.trainer - training file path too long");
        }
        else if (S_ISREG(st.st_mode))
        {
            strncpy(trainfile, trainpath, PATH_MAX-1);
            trainfile[PATH_MAX-1] = '\0';
        }
        else
            RP_THROW(ctx, "faiss.trainer - path '%s' is something not a file or directory", trainpath);

        fh = fopen(trainfile, "a+");
        if (!fh)
            RP_THROW(ctx, "faiss.trainer - failed to open training file '%s' - %s", trainfile, strerror(errno));
    }

    duk_push_current_function(ctx);
    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("idxthis"));

    duk_push_object(ctx);

    duk_get_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("faissIdx"));
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("faissIdx"));

    /* hold a reference to the index object so it (and the FaissIndex its
       finalizer frees) cannot be collected while this trainer is alive */
    duk_dup(ctx, -2);
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("idxref"));

    duk_get_prop_string(ctx, -2, "settings");
    if(S_ISREG(st.st_mode))
    {
        duk_size_t vsize=0;
        duk_get_prop_string(ctx, -1, "dimension");
        vsize = 4 * (duk_size_t)duk_get_int(ctx, -1);
        duk_pop(ctx);
        //check file against dim and set rows
        if( (duk_size_t)st.st_size % vsize)
        {
            fclose(fh);
            RP_THROW(ctx, "faiss.trainer - invalid file size (%lu) for dim==%lu", st.st_size, vsize/4);
        }

        duk_push_int(ctx, (int)(st.st_size/vsize));
        duk_rp_put_prop_string_ro(ctx, -2, "loadedRows");
    }
    duk_put_prop_string(ctx, -2, "settings");


    duk_push_pointer(ctx, fh);
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("fh"));

    duk_push_int(ctx, get_thread_num());
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("trainerOriginThr"));
    duk_push_int(ctx, (int)getpid());
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("trainerOriginPid"));

    duk_push_c_function(ctx, trainer_free_, 1);
    duk_set_finalizer(ctx, -2);

    duk_push_c_function(ctx, add_trainvec_fp16, 1);
    duk_put_prop_string(ctx, -2, "addTrainingfp16");

    duk_push_c_function(ctx, add_trainvec_fp32, 1);
    duk_put_prop_string(ctx, -2, "addTrainingfp32");

    duk_push_c_function(ctx, dotrain, 1);
    duk_put_prop_string(ctx, -2, "train");

    duk_push_string(ctx, trainfile);
    duk_rp_put_prop_string_ro(ctx, -2, "trainFile");

    return 1;
}

/* end training */

static void load_index(const char *fname, FaissIndex **out, const char **err, int ro)
{
    int flags = ro ? FAISS_IO_FLAG_MMAP | FAISS_IO_FLAG_READ_ONLY : 0;
    if (access(fname, R_OK) != 0)
    {
        *out = NULL;
        *err = "Could not access file";
        return;
    }
    if (faiss_read_index_fname(fname, flags, out) != 0)
    {
        *out = NULL;
        *err = faiss_get_last_error();
    };
}

#ifdef FAISS_GPU_AVAILABLE
/* Global GPU resources pointer - initialized on first GPU use */
//static GpuResourcesProviderStandard *gpu_resources = NULL;
static FaissGpuResourcesProvider *gpu_resources = NULL;
static duk_ret_t enable_gpu(duk_context *ctx)
{
    FaissIndex *cpu_idx = NULL;
    FaissIndex *gpu_idx = NULL;
//    FaissGpuClonerOptions *options = NULL;
    int device = 0;

    /* Optional device ID argument */
    if (!duk_is_undefined(ctx, 0))
        device = REQUIRE_INT(ctx, 0, "enableGpu - first argument, if provided, must be an integer (GPU device ID)");

    duk_push_this(ctx);
    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("faissIdx"));
    cpu_idx = duk_get_pointer(ctx, -1);
    duk_pop(ctx);

    if (!cpu_idx)
        RP_THROW(ctx, "faiss.enableGpu - Internal error getting index handle");

    /* Check if already on GPU */
    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("isGpu"));
    if (duk_get_boolean_default(ctx, -1, 0))
    {
        duk_pop(ctx);
        duk_push_boolean(ctx, 1);
        return 1;
    }
    duk_pop(ctx);

    /* Initialize GPU resources if needed */
    if (!gpu_resources)
    {
        if (faiss_StandardGpuResources_new(&gpu_resources) != 0)
        {
            const char *err = faiss_get_last_error();
            RP_THROW(ctx, "faiss.enableGpu - Failed to initialize GPU resources: %s", err ? err : "unknown error");
        }
    }

    /* Create cloner options *
    if (faiss_GpuClonerOptions_new(&options) != 0)
    {
        const char *err = faiss_get_last_error();
        RP_THROW(ctx, "faiss.enableGpu - Failed to create cloner options: %s", err ? err : "unknown error");
    } */

    /* Clone index to GPU */
    if (faiss_index_cpu_to_gpu(gpu_resources, device, cpu_idx, &gpu_idx) != 0)
    {
        const char *err = faiss_get_last_error();
        //faiss_GpuClonerOptions_free(options);
        RP_THROW(ctx, "faiss.enableGpu - Failed to transfer index to GPU: %s", err ? err : "unknown error");
    }

    //faiss_GpuClonerOptions_free(options);

    if (!gpu_idx)
        RP_THROW(ctx, "faiss.enableGpu - Failed to create GPU index");

    /* Store the new GPU index pointer */
    duk_push_pointer(ctx, gpu_idx);
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("faissIdx"));

    /* Store the CPU index for potential later use *
    duk_push_pointer(ctx, cpu_idx);
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("faissCpuIdx"));
    */

    // free old cpu index
    faiss_Index_free(cpu_idx);

    /* Mark as GPU index */
    duk_push_boolean(ctx, 1);
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("isGpu"));

    /* Update settings to reflect GPU status */
    duk_get_prop_string(ctx, -1, "settings");
    duk_push_boolean(ctx, 1);
    duk_rp_put_prop_string_ro(ctx, -2, "onGpu");
    duk_push_int(ctx, device);
    duk_rp_put_prop_string_ro(ctx, -2, "gpuDevice");
    duk_pop(ctx);

    duk_push_boolean(ctx, 1);
    return 1;
}
#endif

FaissIndexType faiss_detect_type(FaissIndex* idx, int* pqM, int* pqBits, int *mapped);

/* free the index.  As a finalizer the index object is the argument at the top
   of the stack.  Copies of the object on other threads share the raw pointer,
   so only the copy on the thread+process that created the index frees it. */
static duk_ret_t faiss_idx_free_(duk_context *ctx)
{
    int othr = -1, opid = -1;

    if (duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("thread_num")))
        othr = duk_get_int(ctx, -1);
    duk_pop(ctx);
    if (duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("pid_num")))
        opid = duk_get_int(ctx, -1);
    duk_pop(ctx);

    if (othr != get_thread_num() || opid != (int)getpid())
        return 0;

    duk_get_prop_string(ctx, -1, DUK_HIDDEN_SYMBOL("faissIdx"));
    FaissIndex *idx = duk_get_pointer(ctx, -1);
    duk_pop(ctx);

    if (idx)
        faiss_Index_free(idx);
    duk_push_pointer(ctx, NULL);
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("faissIdx"));
    return 0;
}

static void push_faiss_obj(duk_context *ctx, FaissIndex *idx, FaissMetricType mtype, int dim, double rows)
{
    const char *mtype_str = "innerProduct", *type_str="Unknown";
    int pqm, pqb, mapped;
    FaissIndexType type = faiss_detect_type(idx, &pqm, &pqb, &mapped);

    switch (type)
    {
    case FAISS_INDEX_FLAT:
        type_str = "Flat";
        break;
    case FAISS_INDEX_PQ:
        type_str = "PQ";
        break;
    case FAISS_INDEX_IVFFLAT:
        type_str = "IVFFlat";
        break;
    case FAISS_INDEX_IVFPQ:
        type_str = "IVFPQ";
        break;
    case FAISS_INDEX_IVFSCALAR:
        type_str = "IVFScalar";
        break;
    /* seems to be missing from this build?
    case FAISS_INDEX_IVFRSQ:
        type_str =  "IVFRSQ";
        break;
    */
    case FAISS_INDEX_HNSWFLAT:
        type_str = "HNSWFlat";
        break;
    case FAISS_INDEX_HNSWPQ:
        type_str = "HNSWPQ";
        break;
    case FAISS_INDEX_HNSWSQ:
        type_str = "HNSWSQ";
        break;
    case FAISS_INDEX_LSH:
        type_str = "LSH";
        break;
    case FAISS_INDEX_BIN_FLAT:
        type_str = "BinFlat";
        break;
    case FAISS_INDEX_BIN_IVFFLAT:
        type_str = "BinIVFFlat";
        break;
    /*
    case FAISS_INDEX_SHARD:
        type_str =  "Shard";
        break;
    case FAISS_INDEX_PROXY:
        type_str =  "Proxy";
        break;
    */
    default:
        type_str = "Unknown";
        break;
    }

    switch (mtype)
    {
    case METRIC_INNER_PRODUCT:
        mtype_str = "innerProduct";
        break;
    case METRIC_L2:
        mtype_str = "l2";
        break;
    case METRIC_L1:
        mtype_str = "l1";
        break;
    case METRIC_Linf:
        mtype_str = "infinity";
        break;
    case METRIC_Lp:
        mtype_str = "lp";
        break;
    case METRIC_Canberra:
        mtype_str = "canberra";
        break;
    case METRIC_BrayCurtis:
        mtype_str = "brayCurtis";
        break;
    case METRIC_JensenShannon:
        mtype_str = "jensenShannon";
    }

    duk_push_object(ctx);

    duk_push_pointer(ctx, idx);
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("faissIdx"));

    duk_push_int(ctx, get_thread_num());
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("thread_num"));

    duk_push_int(ctx, (int)getpid());
    duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("pid_num"));

    duk_push_c_function(ctx, faiss_idx_free_, 1);
    duk_set_finalizer(ctx, -2);

    //duk_push_int(ctx, (int)type);
    //duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("type"));

    duk_push_object(ctx); // settings

    duk_push_int(ctx, dim);
    duk_rp_put_prop_string_ro(ctx, -2, "dimension");

    duk_push_number(ctx, rows);
    duk_rp_put_prop_string_ro(ctx, -2, "count");

    //duk_push_string(ctx, type_str);
    //duk_rp_put_prop_string_ro(ctx, -2, "type");

    duk_push_string(ctx, mtype_str);
    duk_rp_put_prop_string_ro(ctx, -2, "metricType");

    duk_push_string(ctx, type_str);
    duk_rp_put_prop_string_ro(ctx, -2, "type");

    if(pqm)
    {
        duk_push_int(ctx, pqm);
        duk_rp_put_prop_string_ro(ctx, -2, "PQm");
    }

    if(pqb)
    {
        duk_push_int(ctx, pqb);
        duk_rp_put_prop_string_ro(ctx, -2, "PQbits");
    }

    if(mapped)
    {
        if(mapped==2)
            duk_push_string(ctx, "IDMap2");
        else
            duk_push_string(ctx, "IDMap");
        duk_rp_put_prop_string_ro(ctx, -2, "map");
    }

    duk_rp_put_prop_string_ro(ctx, -2, "settings");

    duk_push_c_function(ctx, add_fp16, 2);
    duk_put_prop_string(ctx, -2, "addFp16");

    duk_push_c_function(ctx, add_fp32, 2);
    duk_put_prop_string(ctx, -2, "addFp32");

    duk_push_c_function(ctx, save_index, 1);
    duk_put_prop_string(ctx, -2, "save");

    duk_push_c_function(ctx, do_search_fp16, 3);
    duk_put_prop_string(ctx, -2, "searchFp16");

    duk_push_c_function(ctx, do_search_fp32, 3);
    duk_put_prop_string(ctx, -2, "searchFp32");

#ifdef FAISS_GPU_AVAILABLE
    duk_push_c_function(ctx, enable_gpu, 1);
    duk_put_prop_string(ctx, -2, "enableGpu");
#endif

    if (!faiss_Index_is_trained(idx))
    {
        duk_push_c_function(ctx, new_trainer, 1);
        duk_dup(ctx, -2);
        duk_put_prop_string(ctx, -2, DUK_HIDDEN_SYMBOL("idxthis"));
        duk_put_prop_string(ctx, -2, "trainer");
    }
}

// https://github.com/facebookresearch/faiss/wiki/The-index-factory
static duk_ret_t faiss_open_factory(duk_context *ctx)
{
    const char *desc =
        REQUIRE_STRING(ctx, 0, "faiss.openFactory - first argument must be a String (factory index description)");
    int dim =
        REQUIRE_UINT(ctx, 1, "faiss.openFactory - second argument must be a Positive Integer (vector dimensions)");
    const char *mtype_str = NULL;
    FaissIndex *idx;
    FaissMetricType mtype = METRIC_INNER_PRODUCT;

    if (!duk_is_undefined(ctx, 2))
        mtype_str =
            REQUIRE_STRING(ctx, 2, "faiss.openFactory - third argument, if provided, must be a String (metric type)");

    if (mtype_str)
    {
        if (strcasecmp(mtype_str, "innerProduct") == 0 || strcasecmp(mtype_str, "ip") == 0)
        {
            mtype = METRIC_INNER_PRODUCT;
        }
        else if (strcasecmp(mtype_str, "l2") == 0)
        {
            mtype = METRIC_L2;
        }
        else if (strcasecmp(mtype_str, "l1") == 0 || strcasecmp(mtype_str, "manhattan") == 0 ||
                 strcasecmp(mtype_str, "cityBlock") == 0)
        {
            mtype = METRIC_L1;
        }
        else if (strcasecmp(mtype_str, "linf") == 0 || strcasecmp(mtype_str, "infinity") == 0)
        {
            mtype = METRIC_Linf;
        }
        else if (strcasecmp(mtype_str, "lp") == 0)
        {
            mtype = METRIC_Lp;
        }
        else if (strcasecmp(mtype_str, "canberra") == 0)
        {
            mtype = METRIC_Canberra;
        }
        else if (strcasecmp(mtype_str, "braycurtis") == 0)
        {
            mtype = METRIC_BrayCurtis;
        }
        else if (strcasecmp(mtype_str, "jensenshannon") == 0)
        {
            mtype = METRIC_JensenShannon;
        }
        else
            RP_THROW(ctx, "faiss.openFactory - unknown metric type '%s'", mtype_str);
    }

    int err = faiss_index_factory(&idx, dim, desc, mtype);
    if (err)
    {
        const char *errmsg = faiss_get_last_error();
        RP_THROW(ctx, "Index creation failed for desc='%s': %s", desc, errmsg ? errmsg : "unknown error");
    }

    push_faiss_obj(ctx, idx, mtype, dim, 0.0);

    return 1;
}

static duk_ret_t faiss_openidx_fromfile(duk_context *ctx)
{
    const char *fname = REQUIRE_STRING(ctx, 0, "faiss.openIndexFromFile - argument must be a String (filename)");
    int ro = 0;
    int dim = 0;
    double rows = 0.0;
    FaissMetricType mtype = METRIC_INNER_PRODUCT;
    FaissIndex *idx = NULL;
    const char *err = NULL;
    
    if(!duk_is_undefined(ctx,1))
        ro = REQUIRE_BOOL(ctx, 1, "faiss.openIndexFromFile - Second argument, if defined, must be a Boolean (open readonly w memmap)");

    load_index(fname, &idx, &err, ro);

    if (!idx)
        RP_THROW(ctx, "faiss.openIndexFromFile - %s", err);

    dim = faiss_Index_d(idx);
    mtype = faiss_Index_metric_type(idx);
    rows = (double)faiss_Index_ntotal(idx);

    push_faiss_obj(ctx, idx, mtype, dim, rows);

    return 1;
}

/* ==================================================================
 * rp_fgpu_* — GPU coarse-assignment C API (no duktape involved).
 *
 * dlsym'd by rampart-sql's IVFPQ index build (vecindex_ivfpq.cpp) to
 * run the encode stage's nearest-centroid assignment on the GPU: the
 * coarse centroids are uploaded once into a GpuIndexFlat, then each
 * batch is a k=1 search whose labels feed IndexIVF::add_core()'s
 * precomputed_idx — the CPU keeps the (cheap) PQ encode and the
 * on-disk list appends.
 *
 * Exported from EVERY flavor: on CPU builds rp_fgpu_available()
 * returns 0 and create() fails with a message, so the caller's
 * module-probe loop just moves on.  Errors are copied into the
 * caller's buffer (faiss_get_last_error() or a static string).
 * ================================================================== */

typedef struct {
#ifdef FAISS_GPU_AVAILABLE
    FaissStandardGpuResources *res;
    FaissGpuIndex             *gpu;   /* GpuIndexFlat over the centroids */
#endif
    size_t dim;
} rp_fgpu_assigner_t;

static void rp_fgpu_err(char *err, size_t errlen, const char *fallback)
{
    if (!err || !errlen) return;
#ifdef FAISS_GPU_AVAILABLE
    {
        const char *fe = faiss_get_last_error();
        snprintf(err, errlen, "%s", (fe && *fe) ? fe : fallback);
        return;
    }
#endif
    snprintf(err, errlen, "%s", fallback);
}

/* number of usable CUDA devices; 0 on CPU builds or driver problems */
int rp_fgpu_available(void)
{
#ifdef FAISS_GPU_AVAILABLE
    int n = 0;
    if (faiss_get_num_gpus(&n) != 0) return 0;
    return n > 0 ? n : 0;
#else
    return 0;
#endif
}

/* Upload `nlist` x `dim` centroids; returns an opaque assigner handle
 * or NULL (err filled).  metric_inner_product selects IP vs L2 — MUST
 * match the coarse quantizer's metric or assignments will differ from
 * the CPU path's. */
void *rp_fgpu_assigner_create(const float *centroids, size_t nlist,
                              size_t dim, int metric_inner_product,
                              char *err, size_t errlen)
{
#ifdef FAISS_GPU_AVAILABLE
    rp_fgpu_assigner_t *a = NULL;
    FaissIndexFlat *flat = NULL;

    if (!centroids || nlist == 0 || dim == 0) {
        rp_fgpu_err(err, errlen, "rp_fgpu_assigner_create: bad args");
        return NULL;
    }
    if (rp_fgpu_available() <= 0) {
        rp_fgpu_err(err, errlen, "rp_fgpu_assigner_create: no usable GPU");
        return NULL;
    }
    a = calloc(1, sizeof(*a));
    if (!a) {
        rp_fgpu_err(err, errlen, "rp_fgpu_assigner_create: oom");
        return NULL;
    }
    a->dim = dim;
    if (faiss_IndexFlat_new_with(&flat, (idx_t)dim,
                                 metric_inner_product
                                     ? METRIC_INNER_PRODUCT
                                     : METRIC_L2) != 0 ||
        faiss_Index_add((FaissIndex *)flat, (idx_t)nlist, centroids) != 0) {
        rp_fgpu_err(err, errlen, "rp_fgpu_assigner_create: centroid index");
        goto fail;
    }
    if (faiss_StandardGpuResources_new(&a->res) != 0) {
        rp_fgpu_err(err, errlen, "rp_fgpu_assigner_create: gpu resources");
        goto fail;
    }
    if (faiss_index_cpu_to_gpu((FaissGpuResourcesProvider *)a->res,
                               /*device*/0, (FaissIndex *)flat,
                               &a->gpu) != 0) {
        rp_fgpu_err(err, errlen, "rp_fgpu_assigner_create: cpu_to_gpu");
        goto fail;
    }
    faiss_Index_free((FaissIndex *)flat);   /* GPU clone owns a copy */
    return a;
fail:
    if (flat) faiss_Index_free((FaissIndex *)flat);
    if (a && a->res) faiss_StandardGpuResources_free(a->res);
    free(a);
    return NULL;
#else
    (void)centroids; (void)nlist; (void)dim; (void)metric_inner_product;
    rp_fgpu_err(err, errlen, "rp_fgpu_assigner_create: not a GPU build");
    return NULL;
#endif
}

/* Assign each of the n vectors to its nearest centroid; out_labels
 * receives n int64 list numbers.  0 on success, -1 on error (err
 * filled) — the caller falls back to CPU assignment. */
int rp_fgpu_assign(void *vh, size_t n, const float *vecs,
                   int64_t *out_labels, char *err, size_t errlen)
{
#ifdef FAISS_GPU_AVAILABLE
    rp_fgpu_assigner_t *a = (rp_fgpu_assigner_t *)vh;
    float *dist;
    int rc;

    if (!a || !a->gpu || !vecs || !out_labels || n == 0) {
        rp_fgpu_err(err, errlen, "rp_fgpu_assign: bad args");
        return -1;
    }
    dist = malloc(n * sizeof(float));
    if (!dist) {
        rp_fgpu_err(err, errlen, "rp_fgpu_assign: oom");
        return -1;
    }
    rc = faiss_Index_search((FaissIndex *)a->gpu, (idx_t)n, vecs, 1,
                            dist, (idx_t *)out_labels);
    free(dist);
    if (rc != 0) {
        rp_fgpu_err(err, errlen, "rp_fgpu_assign: search failed");
        return -1;
    }
    return 0;
#else
    (void)vh; (void)n; (void)vecs; (void)out_labels;
    rp_fgpu_err(err, errlen, "rp_fgpu_assign: not a GPU build");
    return -1;
#endif
}

void rp_fgpu_assigner_destroy(void *vh)
{
#ifdef FAISS_GPU_AVAILABLE
    rp_fgpu_assigner_t *a = (rp_fgpu_assigner_t *)vh;
    if (!a) return;
    if (a->gpu) faiss_Index_free((FaissIndex *)a->gpu);
    if (a->res) faiss_StandardGpuResources_free(a->res);
    free(a);
#else
    (void)vh;
#endif
}

#ifdef LANGTOOLS_MAIN_INCLUDE
static duk_ret_t open_faiss(duk_context *ctx)
#else
duk_ret_t duk_open_module(duk_context *ctx)
#endif
{
#if defined(_WIN32) && defined(LT_ENABLE_GPU)
    {   /* the engine is delay-loaded: load it now, finding its CUDA runtime */
        char eerr[512];
        if (lt_engine_load(LT_ENGINE_DLL, LT_CUDA_MAJOR, eerr, sizeof eerr) != 0)
            RP_THROW(ctx, "rampart-faiss: %s", eerr);
    }
#endif
    duk_push_object(ctx);

    duk_push_c_function(ctx, faiss_open_factory, 3);
    duk_put_prop_string(ctx, -2, "openFactory");

    duk_push_c_function(ctx, faiss_openidx_fromfile, 2);
    duk_put_prop_string(ctx, -2, "openIndexFromFile");
    return 1;
}
