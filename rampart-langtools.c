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
#include <stdbool.h>

#include "llama.h"
#include "llama_gen_shim.h"
#include "rampart-langtools.h"
#include "rampart.h"

/* this module's version; bump it when the module changes (see rampart.h) */
RP_MODULE_VERSION("0.8.0");
#include "spm_c_wrapper.h"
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

#ifdef __APPLE__
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

// --- CUDA availability check ---
#if ( defined(LT_ENABLE_GPU) && !defined(__APPLE__) )
#define HAVE_CUDA 1
#include <cuda_runtime.h>
#else
#define HAVE_CUDA 0
#endif


#define LANGTOOLS_MAIN_INCLUDE

/* the amalgamated units skip their own includes (guard above), so provide
 * the shared chunker header here for rampart-llamacpp.c's embed path */
#include "rp-chunker.h"
#include "rp-embed-cache.h"
#include "mtmd.h"             /* rampart-llamacpp.c's multimodal projector calls */
#include "mtmd-helper.h"
#include "lt_ggml_dl.h"        /* LT_SHARED_GGML: lazy load of the dlopen'd ggml backends */

/* *******************************************************
                LLAMACPP INCLUDE
   ******************************************************* */

#include "rampart-llamacpp.c"

/* *******************************************************
                SENTENCEPIECE INCLUDE
   ******************************************************* */

#include "rampart-sentencepiece.c"

/* **************************************************
                FAISS INCLUDE
   ************************************************** */

#include "rampart-faiss.c"


/* **************************************************
   Initialize module
   ************************************************** */

duk_ret_t duk_open_module(duk_context *ctx)
{
    duk_push_object(ctx);
    open_llama(ctx);
    duk_put_prop_string(ctx, -2, "llamacpp");

    open_sentencepiece(ctx);
    duk_put_prop_string(ctx, -2, "sentencepiece");

    open_faiss(ctx);
    duk_put_prop_string(ctx, -2, "faiss");

    return 1;
}
#undef LANGTOOLS_MAIN_INCLUDE
