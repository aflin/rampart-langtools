cmake_minimum_required(VERSION 3.15)
project(rampart_langtools C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optional suffix for GPU-related output files (e.g., -DSUFFIX=cuda)
set(SUFFIX "" CACHE STRING "Suffix appended to GPU-related output filenames")
if(SUFFIX)
  set(LT_NAME_SUFFIX "_${SUFFIX}")
else()
  set(LT_NAME_SUFFIX "")
endif()

# Common compile flags
add_compile_options(-Wall -g -O3)
set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS} -std=c++17")

if(APPLE)

  if(CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
    option(LT_ENABLE_GPU "Enable GPU acceleration" ON)
    SET(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mmacosx-version-min=11.0 -arch arm64")
    SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mmacosx-version-min=11.0 -arch arm64")
    # ASM too: ggml-metal's embed .s (enable_language(ASM)) otherwise
    # assembles at the HOST macOS version and ld warns "built for newer
    # macOS version (15.0) than being linked (11.0)" on every consumer.
    SET(CMAKE_ASM_FLAGS "${CMAKE_ASM_FLAGS} -mmacosx-version-min=11.0 -arch arm64")
  else()
    option(LT_ENABLE_GPU "Enable GPU acceleration" OFF)
  endif()

  # OpenMP: vendored libomp (extern/llvm-openmp), built at the 11.0 floor by
  # extern/extern.cmake — brew's prebuilt libomp.a is stamped at the HOST
  # macOS version and drew ld version-mismatch warnings on every module link
  # (and could reference newer-than-11.0 symbols).  LT_LIBOMP_A /
  # LT_LIBOMP_INCLUDE are set there.

elseif(WIN32)
  # native Windows (llvm-mingw) -- see cmake/windows.cmake
  option(LT_ENABLE_GPU "Enable GPU acceleration" OFF)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/windows.cmake)
  if(LT_ENABLE_GPU)
    # a GPU flavor (cu12, cu13) is its own, smaller build: its CUDA engine is
    # built with MSVC, the modules with llvm-mingw -- see cmake/windows/gpu.cmake
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/windows/gpu.cmake)
    return()
  endif()

else()
  # LINUX

  option(LT_ENABLE_GPU "Enable GPU acceleration" OFF)

endif()




include(${CMAKE_CURRENT_SOURCE_DIR}/extern/extern.cmake)

# Several ggml-cpu ISA tiers inside ONE module, picked by CPUID at runtime, so a
# shipped CPU build runs on any x86-64 without giving up AVX2/AVX-512 speed on
# hardware that has them.  Must come after extern.cmake (needs the ggml-cpu target).
if(NOT LT_SHARED_GGML)   # shared mode: upstream's dlopen'd libggml-cpu-<isa>.so tiers instead
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ggml-cpu-tiers.cmake)
endif()

if(TARGET lt-ggml-cpu-tiers)
    # the x64 tier IS libggml-cpu.a (namespaced), so the archive itself must leave the
    # link line -- otherwise it would still define ggml_backend_cpu_reg and could
    # satisfy that reference ahead of the dispatcher, depending on link order.
    list(REMOVE_ITEM LIBS
        ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/libggml-cpu.a)
    list(REMOVE_ITEM LLAMA_LIBS
        ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/libggml-cpu.a)
endif()

# Resolve rampart's install prefix (its process.installPath; modules install to
# <prefix>/modules, headers come from <prefix>/include).  Normally we ask the rampart
# binary, but the cross-glibc ovens can't: they mount the host's rampart install into
# an OLDER-glibc manylinux container, and a rampart built against a newer glibc than
# the container provides won't even execute there ("/lib64/libc.so.6: version
# GLIBC_2.xx not found").  The oven already knows the prefix, so it passes
# -DRP_PATH=<prefix> to skip running the binary entirely.
if(NOT RP_PATH)
  find_program(RAMPART_EXECUTABLE rampart)
  if(NOT RAMPART_EXECUTABLE)
    message(FATAL_ERROR "rampart not found in PATH (or pass -DRP_PATH=<rampart install prefix>)")
  endif()
  execute_process(
    COMMAND ${RAMPART_EXECUTABLE} -c "console.log(process.installPath)"
    RESULT_VARIABLE _res
    OUTPUT_VARIABLE RP_PATH
    ERROR_VARIABLE  _err
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(NOT _res EQUAL 0)
    message(FATAL_ERROR "rampart get installPath failed: ${_err}")
  endif()
endif()
message(STATUS "rampart install prefix (RP_PATH) = ${RP_PATH}")


include_directories(
  ${RP_PATH}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/extern/faiss
  ${CMAKE_CURRENT_SOURCE_DIR}/extern/sentencepiece/src
  ${CMAKE_CURRENT_SOURCE_DIR}/extern/sentencepiece/wrapper
  ${CMAKE_CURRENT_SOURCE_DIR}/extern/llama.cpp/
  ${CMAKE_CURRENT_SOURCE_DIR}/extern/llama.cpp/include
  ${CMAKE_CURRENT_SOURCE_DIR}/extern/llama.cpp/ggml/include/
  ${CMAKE_CURRENT_SOURCE_DIR}/extern/llamacpp/wrapper
)

# Libraries
set(LIBS
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/common/libllama-common.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/common/libllama-common-base.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/src/libllama.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/libggml.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/libggml-cpu.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/libggml-base.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/sentencepiece/src/libsentencepiece.a
    spm_c_wrapper_obj
    llama_gen_shim_obj
    ${CMAKE_CURRENT_BINARY_DIR}/extern/faiss/c_api/libfaiss_c.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/faiss/faiss/libfaiss.a
    -lpthread
    -lm
)

set(LLAMA_LIBS
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/common/libllama-common.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/common/libllama-common-base.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/src/libllama.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/libggml.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/libggml-cpu.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/libggml-base.a
    -lpthread
    -lm
)

# mtmd (multimodal projector) -- rampart-llamacpp ONLY, and ahead of LLAMA_LIBS
# on the link line (it depends on libllama/libggml).  See extern/extern.cmake.
set(MTMD_LIBS
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/tools/mtmd/libmtmd.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/vendor/hash/libvendor-hash.a
    # image decoding (Wuffs replaced the header-only stb in llama.cpp b13xxx, #34268)
    ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/vendor/wuffs/libvendor-wuffs.a
)

if(LT_SHARED_GGML)
  # Shared llama.cpp (extern/extern.cmake): link the targets -- libllama-common.so,
  # libllama.so, libmtmd.so, libggml.so, libggml-base.so in ${LT_GGML_LIBDIR}.  No
  # backend is linked: ggml dlopens libggml-cpu-<isa>.so / libggml-cuda.so from that
  # directory at runtime (lt_ggml_dl.h).  libllama-common-base stays a static archive.
  set(_lt_llama_common llama-common)
  if(WIN32)
    set(_lt_llama_common lt-llama-common)   # static: see extern/extern.cmake
  endif()
  set(_lt_llama_shared
      ${_lt_llama_common}
      ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/common/libllama-common-base.a
      llama ggml ggml-base)
  foreach(_v LIBS LLAMA_LIBS)
    list(FILTER ${_v} EXCLUDE REGEX "extern/llama\\.cpp/(common|src|ggml/src)/lib")
    list(INSERT ${_v} 0 ${_lt_llama_shared})
  endforeach()
  set(MTMD_LIBS mtmd)
endif()

set(FAISS_LIBS
    ${CMAKE_CURRENT_BINARY_DIR}/extern/faiss/c_api/libfaiss_c.a
    ${CMAKE_CURRENT_BINARY_DIR}/extern/faiss/faiss/libfaiss.a
    -lpthread
    -lm
)

set(SP_LIBS
    ${CMAKE_CURRENT_BINARY_DIR}/extern/sentencepiece/src/libsentencepiece.a
    spm_c_wrapper_obj
    llama_gen_shim_obj
    -lpthread
)

#Simple helper to find files
function(find_library_in_dirs OUTVAR FILENAME)
    set(dirs ${ARGN})
    set(found "")
    foreach(d ${dirs})
        if(EXISTS "${d}/${FILENAME}")
            set(found "${d}/${FILENAME}")
            break()
        endif()
    endforeach()

    # Return the result to the caller
    set(${OUTVAR} "${found}" PARENT_SCOPE)
endfunction()

# find_libraries_in_dirs(
#   OUT_LIST_VAR
#   FILES <file1> [file2 ...]
#   DIRS  <dir1>  [dir2  ...]
#   [PREFIX <var_prefix>]           # default: LIB_
# )

# right now, we just need the list and are ignoring set vars

function(find_libraries_in_dirs OUT_LIST_VAR)
    set(options)
    set(oneValueArgs PREFIX)
    set(multiValueArgs FILES DIRS)
    cmake_parse_arguments(FLID "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if(NOT FLID_FILES OR NOT FLID_DIRS)
        message(FATAL_ERROR "find_libraries_in_dirs: require FILES and DIRS.")
    endif()

    if(NOT FLID_PREFIX)
        set(FLID_PREFIX "LIB_")
    endif()

    set(_found_list "")
    set(_missing "")

    foreach(LIBFILE IN LISTS FLID_FILES)
        set(_found "")
        foreach(D IN LISTS FLID_DIRS)
            if(EXISTS "${D}/${LIBFILE}")
                set(_found "${D}/${LIBFILE}")
                break()
            endif()
        endforeach()

        # Derive variable name: libfoo.so -> LIB_FOO
        get_filename_component(_fname "${LIBFILE}" NAME)
        string(REGEX REPLACE "^lib" "" _base "${_fname}")
        string(REGEX REPLACE "\\..*$" "" _base "${_base}")
        string(TOUPPER "${_base}" _upper)
        set(_var "${FLID_PREFIX}${_upper}")

        # Export per-library variable
        set(${_var} "${_found}" PARENT_SCOPE)

        if(_found)
            list(APPEND _found_list "${_found}")
            message(STATUS "Found ${LIBFILE}: ${_found}")
        else()
            list(APPEND _missing "${LIBFILE}")
        endif()
    endforeach()

    if(_missing)
        list(JOIN _missing ", " _miss_str)
        message(FATAL_ERROR "Missing required libraries: ${_miss_str}")
    endif()

    # Export the list of found paths
    set(${OUT_LIST_VAR} "${_found_list}" PARENT_SCOPE)
endfunction()

# The legacy combined module.  Not distributed or used any longer (its functionality
# is in rampart-llamacpp / rampart-faiss / rampart-sentencepiece), so it is no longer
# built by default: EXCLUDE_FROM_ALL keeps `make rampart-langtools` possible and
# every target_* call below valid, but `make` / `cmake --build` / the ovens skip it.
if(NOT WIN32)   # PE code is not position-independent in that sense; clang rejects -fPIC there
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fPIC")
endif()
add_library(rampart-langtools SHARED EXCLUDE_FROM_ALL
    faiss_detect.cpp
    rampart-langtools.c
    rp-chunker.c
    rp-embed-cache.c
    $<TARGET_OBJECTS:llama_gen_shim_obj>
)

# llama.cpp
add_library(rampart-llamacpp SHARED
    rampart-llamacpp.c
    rp-chunker.c
    rp-embed-cache.c
    $<TARGET_OBJECTS:llama_gen_shim_obj>
)

# faiss
add_library(rampart-faiss SHARED
    faiss_detect.cpp
    rampart-faiss.c
)

# sentencepiece
add_library(rampart-sentencepiece SHARED
    rampart-sentencepiece.c
)

# clip (CLIP image+text embedding in a shared space).  Its ggml-facing shim links
# the SAME ggml rampart-llamacpp builds -- one ggml in the tree, no second copy.
add_library(rampart-clip SHARED
    rampart-clip.c
    extern/clip/clip_shim.cpp
)
target_include_directories(rampart-clip PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/extern/clip)
# llama + llama-common included: rampart-clip links LLAMA_LIBS by file
# path (libllama-common.a etc.); without the target-level edges a fresh
# parallel build can reach the link step before those archives exist
# ("No rule to make target ... libllama-common.a").
if(TARGET ggml-cpu)          # absent in LT_SHARED_GGML builds (ggml-cpu-<isa> tiers, via ggml)
  add_dependencies(rampart-clip ggml ggml-cpu ggml-base llama llama-common)
else()
  add_dependencies(rampart-clip ggml ggml-base llama llama-common)
endif()
# clip's per-platform link options (soname/install_name, -Bsymbolic-functions,
# and --exclude-libs to hide the vendored ggml) live in the Apple / Linux
# target_link_options blocks below, alongside the other modules'.

if(LT_ENABLE_GPU)
    target_compile_definitions(rampart-langtools PRIVATE LT_ENABLE_GPU=1)
    target_compile_definitions(rampart-llamacpp PRIVATE LT_ENABLE_GPU=1)
    target_compile_definitions(rampart-faiss PRIVATE LT_ENABLE_GPU=1)
    target_compile_definitions(rampart-clip PRIVATE LT_ENABLE_GPU=1)

    # A manual CUDA toolkit install (e.g. /usr/local/cuda on Debian 11, drivers
    # from NVIDIA rather than apt) doesn't put cublas_v2.h and friends on the
    # default include path the way apt's CUDA does on Debian 12. Add it when
    # present; harmless where the toolkit headers are already on the search path.
    if(EXISTS "/usr/local/cuda/include")
        target_include_directories(rampart-langtools PRIVATE /usr/local/cuda/include)
        target_include_directories(rampart-llamacpp PRIVATE /usr/local/cuda/include)
        target_include_directories(rampart-faiss PRIVATE /usr/local/cuda/include)
        target_include_directories(rampart-clip PRIVATE /usr/local/cuda/include)
    endif()
endif()

# rampart-llamacpp GPU-arch guard: bake the native-SASS sm list (the -real archs from
# CMAKE_CUDA_ARCHITECTURES, e.g. "87 90 100 120") into LT_CUDA_SM_LIST.  At init,
# rampart-llamacpp.c compares the device's compute capability against it and throws a
# clean error on a mismatch instead of letting ggml abort mid-graph (e.g. a cu12 module
# on a Blackwell GB10 / sm_121).  -virtual (PTX) archs are excluded on purpose: ggml's
# family-specific 'a' kernels don't JIT across SM versions.  No CUDA language / kernel
# needed -- it's a host-side cudaGetDeviceProperties check.
if(LT_ENABLE_GPU AND NOT APPLE)
    set(_lt_sm "")
    foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
        if(_a MATCHES "^([0-9]+)(-real)?$")          # numeric / -real archs; skip -virtual
            string(APPEND _lt_sm "${CMAKE_MATCH_1} ")
        endif()
    endforeach()
    string(STRIP "${_lt_sm}" _lt_sm)
    message(STATUS "rampart-langtools: GPU-arch guard sm list = ${_lt_sm}")
    target_compile_definitions(rampart-llamacpp PRIVATE "LT_CUDA_SM_LIST=\"${_lt_sm}\"")
    # rampart-clip uses the SAME ggml (real-arch SASS) -> same guard, same list.
    target_compile_definitions(rampart-clip PRIVATE "LT_CUDA_SM_LIST=\"${_lt_sm}\"")
    if(LT_SHARED_GGML)
      # the single shared module has no compiled-in list: it reads the backend dir's
      # sm.list at runtime (ggml-rampart-cuda-pick.h), as rampart-onnx does for onnx-cuNN/
      file(WRITE "${LT_GGML_LIBDIR}/sm.list" "${_lt_sm}\n")
    endif()
endif()


if(APPLE)

  ##########  APPLE ############
  if(LT_ENABLE_GPU AND NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64") 
    message(FATAL_ERROR "Cannot build for GPU on Apple x86_64")
  endif()

  execute_process(
    COMMAND brew --prefix
    OUTPUT_VARIABLE BREW_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )

  if (NOT BREW_PREFIX)
    message(FATAL_ERROR "brew package manager is required")
  endif()

  # Extra includes on macOS (LT_LIBOMP_INCLUDE: vendored libomp, built by
  # extern/extern.cmake at configure time)
  include_directories(
   "${BREW_PREFIX}/include"
   "${LT_LIBOMP_INCLUDE}"
  )

  # Extra compile flags
  add_compile_options(-Wno-deprecated-declarations)

  # Where to look on macOS
  set(LIB_DIRS
    "${BREW_PREFIX}/lib"
    /usr/lib
    /usr/local/lib
    /opt/homebrew/lib
    /opt/local/lib
    /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/usr/lib/
    /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib
  )

  # libomp: always the vendored 11.0-floor build (LT_LIBOMP_A from
  # extern/extern.cmake) — never a brew/system copy stamped at the host
  # macOS version.
  set(LIB_FILES
    libcurl.tbd
  )
  find_libraries_in_dirs(FOUND_LIBS FILES ${LIB_FILES} DIRS ${LIB_DIRS} PREFIX LIB_)

  set(LLAMA_LIB_FILES
    libcurl.tbd
  )
  find_libraries_in_dirs(LLAMA_FOUND_LIBS FILES ${LLAMA_LIB_FILES} DIRS ${LIB_DIRS} PREFIX LIB_)

  list(APPEND FAISS_LIBS ${LT_LIBOMP_A})

  list(APPEND LIBS
          ${FOUND_LIBS}
          ${LT_LIBOMP_A}
          ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/ggml-blas/libggml-blas.a
          ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/ggml-metal/libggml-metal.a
  )
  list(APPEND LLAMA_LIBS
          ${LLAMA_FOUND_LIBS}
          ${LT_LIBOMP_A}
          ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/ggml-blas/libggml-blas.a
          ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/ggml-metal/libggml-metal.a
  )

  target_link_options(rampart-langtools PRIVATE
    "-Wl,-headerpad_max_install_names"
    "-Wl,-undefined,dynamic_lookup"
    "-Wl,-install_name,@rpath/rampart-langtools${LT_NAME_SUFFIX}.so"
  )

  target_link_options(rampart-llamacpp PRIVATE
    "-Wl,-headerpad_max_install_names"
    "-Wl,-undefined,dynamic_lookup"
    "-Wl,-install_name,@rpath/rampart-llamacpp${LT_NAME_SUFFIX}.so"
  )

  target_link_options(rampart-faiss PRIVATE
    "-Wl,-headerpad_max_install_names"
    "-Wl,-undefined,dynamic_lookup"
    "-Wl,-install_name,@rpath/rampart-faiss${LT_NAME_SUFFIX}.so"
  )

  target_link_options(rampart-sentencepiece PRIVATE
    "-Wl,-headerpad_max_install_names"
    "-Wl,-undefined,dynamic_lookup"
    "-Wl,-install_name,@rpath/rampart-sentencepiece.so"
  )

  target_link_options(rampart-clip PRIVATE
    "-Wl,-headerpad_max_install_names"
    "-Wl,-undefined,dynamic_lookup"
    "-Wl,-install_name,@rpath/rampart-clip${LT_NAME_SUFFIX}.so"
    # macOS symbol hiding (the -Wl,--exclude-libs equivalent -- -hidden-l / an
    # -exported_symbols_list of just _duk_open_module) is deferred with the macOS
    # port; a two-level namespace already binds each module to its own ggml.
  )

  # Frameworks
  target_link_libraries(rampart-langtools PRIVATE
    "-framework Foundation"
    "-framework Metal"
    "-framework MetalKit"
    "-framework Accelerate"
  )
  target_link_libraries(rampart-llamacpp PRIVATE
    "-framework Foundation"
    "-framework Metal"
    "-framework MetalKit"
    "-framework Accelerate"
  )
  target_link_libraries(rampart-faiss PRIVATE
    "-framework Foundation"
    "-framework Accelerate"
  )

elseif(WIN32)

  ############ Windows ##############
  # faiss: OpenMP from llvm-mingw (clang's __kmpc_* -> libomp; libomp.dll is
  # beside rampart.exe), BLAS/LAPACK from OpenBLAS's import library (see
  # cmake/windows/openblas.cmake).  No CUDA, no system library search.
  find_package(OpenMP REQUIRED)
  list(APPEND LIBS       OpenMP::OpenMP_CXX ${BLAS_LIBRARIES})
  list(APPEND FAISS_LIBS OpenMP::OpenMP_CXX ${BLAS_LIBRARIES})
  # rampart-sentencepiece does not use the llama generation shim; an ELF .so
  # may carry it with its llama references unresolved, a DLL may not
  list(REMOVE_ITEM SP_LIBS llama_gen_shim_obj)
  # ggml names its archives without the "lib" prefix under MinGW (ggml.a,
  # ggml-base.a, ggml-cpu.a); the other llama.cpp archives keep it
  foreach(_v LIBS LLAMA_LIBS)
    string(REGEX REPLACE "ggml/src/lib(ggml[^/;]*\\.a)" "ggml/src/\\1" ${_v} "${${_v}}")
  endforeach()

  # faiss opens index files itself (fopen in impl/io.cpp ...): through the
  # compat layer, as rampart-sql's faiss, so that paths mean what they mean
  # to rampart -- UTF-8, and "/tmp" mapped -- and an index saved by save()
  # is the file openIndexFromFile() finds.  read/write stay the C runtime's:
  # faiss has members of those names (rp_compat_cxx.h).
  if(RP_COMPAT_CXX)
    target_include_directories(faiss PRIVATE ${RP_COMPAT_INC})
    target_compile_options(faiss PRIVATE "SHELL:-include \"${RP_COMPAT_CXX}\"" -DRP_CXX_NO_RW)
  else()
    message(WARNING "rampart's rp_compat_cxx.h not found: faiss index files bypass "
                    "rampart's path handling (\"/tmp\" is not mapped)")
  endif()

  # rampart's import library and compat layer (cmake/windows.cmake); linked as
  # C++ since each carries C++ objects (ggml, faiss, the shims)
  foreach(_m rampart-langtools rampart-llamacpp rampart-faiss rampart-sentencepiece rampart-clip)
    lt_win_module(${_m})
    set_target_properties(${_m} PROPERTIES LINKER_LANGUAGE CXX)
  endforeach()

else()

  ############ Linux ##############

  set(LIB_DIRS
    /lib
    /usr/lib
    /usr/lib64
    /usr/local/lib
    /usr/lib/x86_64-linux-gnu
    /usr/lib/i386-linux-gnu
    /usr/lib/aarch64-linux-gnu
    /usr/lib/arm-linux-gnueabihf
    /usr/local/cuda/lib64
  )

  # OpenMP runtime by compiler: gcc emits GOMP_* -> GNU libgomp (already in the
  # bundle's lib/, shared with rampart-sql's FAISS); clang emits __kmpc_* ->
  # LLVM libomp (libomp5.so -- system on FreeBSD).  macOS uses static libomp.a
  # in its own branch above; this only affects the Linux/FreeBSD path.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(LT_OMP_LIB libgomp.so.1)
  else()
    set(LT_OMP_LIB libomp5.so)
  endif()

  if(LT_ENABLE_GPU)
    set(LIB_FILES
      ${LT_OMP_LIB}
      libopenblas.a
      libgfortran.so.5
      libcudart.so
      libcublas.so
      libcublasLt.so      # ggml-cuda calls cuBLASLt directly since b12627 (FP8 matmul)
      libcuda.so
    )
  else()
    set(LIB_FILES
      ${LT_OMP_LIB}
      libopenblas.a
      libgfortran.so.5
    )
  endif()

  find_libraries_in_dirs(FOUND_LIBS FILES ${LIB_FILES} DIRS ${LIB_DIRS} PREFIX LIB_)

  if(LT_ENABLE_GPU AND LT_SHARED_GGML)
    # libggml-cuda.so is dlopen'd at runtime, not linked.  cudart stays linked: the
    # fork guard / GPU-arch guard in rampart-llamacpp.c call it directly.
    list(APPEND LIBS       ${FOUND_LIBS})
    list(APPEND LLAMA_LIBS ${FOUND_LIBS})
  elseif(LT_ENABLE_GPU)
    list(APPEND LIBS
      ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/ggml-cuda/libggml-cuda.a
      ${FOUND_LIBS}
    )
    list(APPEND LLAMA_LIBS
      ${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/ggml-cuda/libggml-cuda.a
      ${FOUND_LIBS}
    )
  else()
    list(APPEND LIBS
      ${FOUND_LIBS}
    )
    list(APPEND LLAMA_LIBS
      ${FOUND_LIBS}
    )
  endif()

  # -lpthread again AFTER the static OpenBLAS: it calls pthread_atfork, which
  # glibc < 2.34 provides only in libpthread_nonshared.a (unresolved -> fatal on arm64)
  list(APPEND FAISS_LIBS
    ${FOUND_LIBS}
    -lpthread
  )

  # -Bsymbolic-functions: bind each module's *own* function references to its
  # own definitions at link time, so they are not interposed at load time.
  # rampart dlopen's modules with RTLD_GLOBAL (see duktape/core/module.c), which
  # publishes every module's symbols into the global namespace.  These modules
  # statically link a lot of C++ (faiss/llama.cpp/ggml) and therefore carry their
  # own inline/template copies of libstdc++ internals (std::string, std::regex,
  # locale facets, ...).  Without -Bsymbolic-functions those calls resolve to
  # whatever copy was loaded first -- the rampart executable's, built against an
  # OLDER libstdc++ (max GLIBCXX_3.4.18) than a native gcc build of these modules
  # (GLIBCXX_3.4.30).  The ABI-incompatible mix corrupts std::string state and
  # faiss::index_factory()'s std::regex segfaults at the first openFactory()
  # (with ASLR on; it hides under gdb).  Binding locally keeps each module on one
  # consistent libstdc++.  Linux-only: macOS uses a two-level namespace, so its
  # symbols already bind to the library they were linked against.  (The shipped
  # "oven"/manylinux builds happen to match rampart's old toolchain and so dodge
  # this, but a plain native `cmake .. && make` must not.)
  # rampart-langtools and rampart-llamacpp both carry llama.cpp, and rampart
  # dlopens modules RTLD_GLOBAL.  With -Bsymbolic-functions alone their DATA
  # symbols still interpose: a script that loads both gets ONE copy of each
  # llama.cpp global object, constructed twice and destroyed twice (once when
  # rampart closes the first module, again at exit) -> "double free or
  # corruption" as the process ends.  Plain -Bsymbolic binds data as well as
  # functions, so each module keeps its own globals.
  target_link_options(rampart-langtools PRIVATE
    "-Wl,-soname,@rpath/rampart-langtools${LT_NAME_SUFFIX}.so"
    "-Wl,-Bsymbolic"
    "-Wl,--exclude-libs,libmtmd.a:libvendor-hash.a:libvendor-wuffs.a"   # as rampart-llamacpp, below
  )

  # mtmd's clip_*/mtmd_* stay private to this module (rampart dlopens RTLD_GLOBAL,
  # and rampart-clip exports its own clip_* API); the rest is exported as before.
  target_link_options(rampart-llamacpp PRIVATE
    "-Wl,-soname,@rpath/rampart-llamacpp${LT_NAME_SUFFIX}.so"
    "-Wl,-Bsymbolic"               # data too: see rampart-langtools above
    "-Wl,--exclude-libs,libmtmd.a:libvendor-hash.a:libvendor-wuffs.a"
  )

  target_link_options(rampart-faiss PRIVATE
    "-Wl,-soname,@rpath/rampart-faiss${LT_NAME_SUFFIX}.so"
    "-Wl,-Bsymbolic-functions"
  )

  # clip: same as the others (own libstdc++/ggml statics need local binding), PLUS
  # --exclude-libs,ALL to fully hide the vendored ggml/gguf/stb symbols.  rampart
  # dlopens modules RTLD_GLOBAL, and rampart-llamacpp.so also statically links ggml;
  # -Bsymbolic-functions binds clip's own ggml *function* calls locally, and
  # --exclude-libs stops clip exporting those symbols at all -- so the two modules'
  # ggml never interpose, even when they differ (a CUDA llamacpp vs a CPU clip).
  # Only duk_open_module (clip's own object) stays exported.
  target_link_options(rampart-clip PRIVATE
    "-Wl,-soname,@rpath/rampart-clip${LT_NAME_SUFFIX}.so"
    "-Wl,-Bsymbolic-functions"
    "-Wl,--exclude-libs,ALL"
  )

  ## OLD LINUX
  include(CheckCXXSourceCompiles)

  set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS} -std=c++17")
  set(FS_TEST_SRC "
  #include <filesystem>
  int main() {
      auto p = std::filesystem::current_path();
      (void)p;
      return 0;
  }")


  # Try with no extra lib (GCC>=9 / modern Clang)
  unset(CMAKE_REQUIRED_LIBRARIES)
  check_cxx_source_compiles("${FS_TEST_SRC}" HAS_FS_NO_LINK)

  if (HAS_FS_NO_LINK)
      # nothing to do
  else()
      # Try libstdc++fs (older GCC / Clang+libstdc++)
      set(CMAKE_REQUIRED_LIBRARIES stdc++fs)
      check_cxx_source_compiles("${FS_TEST_SRC}" HAS_FS_STDCXXFS)
      if (HAS_FS_STDCXXFS)
          list(APPEND LIBS stdc++fs)
          list(APPEND LLAMA_LIBS stdc++fs)
      else()
          # Try libc++fs (older Clang+libc++)
          set(CMAKE_REQUIRED_LIBRARIES c++fs)
          check_cxx_source_compiles("${FS_TEST_SRC}" HAS_FS_CXXFS)
          if (HAS_FS_CXXFS)
              list(APPEND LIBS stdc++fs)
              list(APPEND LLAMA_LIBS stdc++fs)
          else()
              message(FATAL_ERROR "C++17 <filesystem> not available on this toolchain.")
          endif()
      endif()
  endif()
  ## end old linux


endif()
##end linux

# RPATH "$ORIGIN/../lib" so the langtools .so's find the rampart
# install bundle's libopenblas / libgfortran / libgomp / libquadmath
# under <prefix>/lib/.  Same pattern as rampart-sql.so and
# rampart-graphicsmagick.so in the main build.  $ORIGIN is honoured
# by both glibc's rtld and FreeBSD's rtld.
set(LT_RPATH "\$ORIGIN/../lib")
# the modules that link llama.cpp: rampart-llamacpp, rampart-clip (and the unbuilt
# umbrella).  Only they get the shared llama.cpp dir; faiss, sentencepiece, onnx and
# ocr don't use it and keep plain LT_RPATH.
set(LT_GGML_RPATH "${LT_RPATH}")
# shared mode: ONE unsuffixed rampart-llamacpp.so / rampart-clip.so (from the CPU build)
set(LT_GGML_MOD_SUFFIX "${LT_NAME_SUFFIX}")
if(LT_SHARED_GGML)
  set(LT_GGML_MOD_SUFFIX "")
  if(LT_ENABLE_GPU)
    # a CUDA build contributes only modules/llamacpp-cuNN/ (libggml-cuda.so + sm.list);
    # the modules and the core come from the CPU build
    set_target_properties(rampart-llamacpp rampart-clip PROPERTIES EXCLUDE_FROM_ALL TRUE)
    add_custom_target(lt-ggml-cuda ALL)
    add_dependencies(lt-ggml-cuda ggml-cuda)
  endif()
endif()
if(LT_SHARED_GGML)
  # + the shared llama.cpp beside the module (modules/llamacpp-<variant>/), as DT_RPATH
  # so it wins over LD_LIBRARY_PATH (see extern/extern.cmake)
  set(LT_GGML_RPATH "\$ORIGIN/${LT_GGML_DIR_NAME}:\$ORIGIN/../lib")
  foreach(_m rampart-langtools rampart-llamacpp rampart-clip)
    if(WIN32)
      # no RPATH: the DLLs are delay-loaded, and loaded by path from modules\llamacpp
      # at require() (lt_ggml_dl_open, lt_ggml_dl.h)
      target_link_libraries(${_m} PRIVATE delayimp)
      foreach(_d llama mtmd ggml ggml-base)
        target_link_options(${_m} PRIVATE -Wl,--delayload=${_d}.dll)
      endforeach()
    else()
      target_link_options(${_m} PRIVATE "-Wl,--disable-new-dtags")
    # the build tree mirrors the install (llamacpp-<variant> -> bin), so the build-tree
    # module can carry the install RPATH as is: no build paths, graft-installable
      set_target_properties(${_m} PROPERTIES BUILD_WITH_INSTALL_RPATH ON)
    endif()
    target_compile_definitions(${_m} PRIVATE LT_GGML_DL=1 "LT_GGML_DIR_NAME=\"${LT_GGML_DIR_NAME}\"")
    # the backends are not link dependencies (dlopen'd): build them, and the server,
    # whenever a module is built so the directory is always complete
    add_dependencies(${_m} ggml llama-server)
  endforeach()
endif()

set_target_properties(
    rampart-langtools
    PROPERTIES SUFFIX ".so"
    PREFIX ""
    OUTPUT_NAME "rampart-langtools${LT_NAME_SUFFIX}"
    INSTALL_RPATH "${LT_GGML_RPATH}"
    BUILD_RPATH   "${LT_GGML_RPATH}"
)

set_target_properties(
    rampart-llamacpp
    PROPERTIES SUFFIX ".so"
    PREFIX ""
    OUTPUT_NAME "rampart-llamacpp${LT_GGML_MOD_SUFFIX}"
    INSTALL_RPATH "${LT_GGML_RPATH}"
    BUILD_RPATH   "${LT_GGML_RPATH}"
)

set_target_properties(
    rampart-clip
    PROPERTIES SUFFIX ".so"
    PREFIX ""
    OUTPUT_NAME "rampart-clip${LT_GGML_MOD_SUFFIX}"
    INSTALL_RPATH "${LT_GGML_RPATH}"
    BUILD_RPATH   "${LT_GGML_RPATH}"
)

set_target_properties(
    rampart-faiss
    PROPERTIES SUFFIX ".so"
    PREFIX ""
    OUTPUT_NAME "rampart-faiss${LT_NAME_SUFFIX}"
    INSTALL_RPATH "${LT_RPATH}"
    BUILD_RPATH   "${LT_RPATH}"
)

set_target_properties(
    rampart-sentencepiece
    PROPERTIES SUFFIX ".so"
    PREFIX ""
    INSTALL_RPATH "${LT_RPATH}"
    BUILD_RPATH   "${LT_RPATH}"
)

if(NOT DEFINED LT_ENABLE_GPU_LAST)
    set(LT_ENABLE_GPU_LAST "unset")
    message(STATUS "GPU set ${LT_ENABLE_GPU}, was not previously set")
else()
    message(STATUS "GPU set ${LT_ENABLE_GPU}, was set ${LT_ENABLE_GPU_LAST}")
endif()

#always rebuild if we change to/from gpu build
if("${LT_ENABLE_GPU}" STREQUAL "${LT_ENABLE_GPU_LAST}")

  #faiss really likes to rebuild unnecessarily
  set(FAISS_C_LIB "${CMAKE_CURRENT_BINARY_DIR}/extern/faiss/c_api/libfaiss_c.a")
  set(FAISS_LIB   "${CMAKE_CURRENT_BINARY_DIR}/extern/faiss/faiss/libfaiss.a")

  set(LLAMA_LIB   "${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/src/libllama.a")
  set(GGML_LIB    "${CMAKE_CURRENT_BINARY_DIR}/extern/llama.cpp/ggml/src/libggml.a")

  set(SP_LIB      "${CMAKE_CURRENT_BINARY_DIR}/extern/sentencepiece/src/libsentencepiece.a")

  if(NOT EXISTS "${FAISS_C_LIB}" OR NOT EXISTS "${FAISS_LIB}")
    add_dependencies(rampart-langtools
      faiss
      faiss_c
    )
    add_dependencies(rampart-faiss
      faiss
      faiss_c
    )
  endif()

  if(NOT EXISTS "${LLAMA_LIB}" OR NOT EXISTS "${GGML_LIB}")
    add_dependencies(rampart-langtools
      llama
      llama-common
      ggml
    )
    add_dependencies(rampart-llamacpp
      llama
      llama-common
      ggml
    )
  endif()

  if(NOT EXISTS "${SP_LIB}")
    add_dependencies(rampart-langtools
      sentencepiece
    )
  endif()
  if(NOT EXISTS "${SP_LIB}")
    add_dependencies(rampart-sentencepiece
      sentencepiece
    )
  endif()
else()
  # build/rebuild from scratch
  if(NOT "${LT_ENABLE_GPU_LAST}" STREQUAL "unset")
    if(LT_ENABLE_GPU)
      message(STATUS "Rebuilding for gpu")
    else()
      message(STATUS "Rebuilding for cpu")
    endif()
  endif()
  add_dependencies(rampart-langtools
    llama
    llama-common
    ggml
    sentencepiece
    faiss
    faiss_c
  )

  add_dependencies(rampart-llamacpp
    llama
    llama-common
    ggml
  )
  add_dependencies(rampart-sentencepiece
    sentencepiece
  )
  add_dependencies(rampart-faiss
    faiss
    faiss_c
  )

endif()




set(LT_ENABLE_GPU_LAST "${LT_ENABLE_GPU}" CACHE INTERNAL "Previous value of LT_ENABLE_GPU")

# Link with all libs
# the umbrella #includes rampart-llamacpp.c, so it needs mtmd exactly as rampart-llamacpp does
target_link_libraries(rampart-langtools PRIVATE ${MTMD_LIBS} ${LIBS})
target_include_directories(rampart-langtools PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/extern/llama.cpp/tools/mtmd)
add_dependencies(rampart-langtools mtmd)

if(TARGET lt-ggml-cpu-tiers)
    target_sources(rampart-langtools PRIVATE ${LT_GGML_CPU_TIER_SOURCES} $<TARGET_OBJECTS:lt-ggml-cpu-tiers>)
    add_dependencies(rampart-langtools lt-cpu-tiers-gen)
endif()

# Link with selected libs
# (stdc++ skipped on Darwin: the CXX driver already links libc++ and the
#  SDK aliases libstdc++ to it -> ld warns "ignoring duplicate libraries";
#  and on Windows, where llvm-mingw's C++ library is libc++ and has no libstdc++)
target_link_libraries(rampart-llamacpp PRIVATE
    ${MTMD_LIBS}
    ${LLAMA_LIBS}
    $<$<NOT:$<OR:$<PLATFORM_ID:Darwin>,$<PLATFORM_ID:Windows>>>:stdc++>
)
target_include_directories(rampart-llamacpp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/extern/llama.cpp/tools/mtmd)
add_dependencies(rampart-llamacpp mtmd)

if(TARGET lt-ggml-cpu-tiers)
    target_sources(rampart-llamacpp PRIVATE ${LT_GGML_CPU_TIER_SOURCES} $<TARGET_OBJECTS:lt-ggml-cpu-tiers>)
    add_dependencies(rampart-llamacpp lt-cpu-tiers-gen)
endif()

# LT_STATIC_SERVER (extern.cmake): build the static llama-server along with the module
if(LT_STATIC_SERVER)
    add_dependencies(rampart-llamacpp llama-server)
    # -pthread explicitly: the faiss setup FORCEs CMAKE_THREAD_LIBS_INIT "" into the
    # cache, so llama-server's Threads link is empty from the second configure on
    # (FreeBSD: "undefined symbol: pthread_create"; macOS has threads in libSystem).
    # Same fix as the shared build's linker flags in extern/extern.cmake.
    if(NOT APPLE AND NOT WIN32)
        target_link_options(llama-server PRIVATE -pthread)
    endif()
    if(TARGET lt-ggml-cpu-tiers)
        # x86 (FreeBSD): give the server the same runtime-picked CPU tiers as the
        # modules.  Added as OBJECTS so they always link and the dispatcher wins over
        # the libggml-cpu.a baseline that upstream's target still lists; the POST_BUILD
        # check proves no baseline code was pulled in anyway (see the script).  The
        # tier objects are generated in this directory: mark them for llama-server's.
        set_source_files_properties(${LT_GGML_CPU_TIER_SOURCES}
            TARGET_DIRECTORY llama-server
            PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
        target_sources(llama-server PRIVATE
            ${LT_GGML_CPU_TIER_SOURCES} $<TARGET_OBJECTS:lt-ggml-cpu-tiers>)
        add_dependencies(llama-server lt-cpu-tiers-gen)
        if(NOT WIN32)
            add_custom_command(TARGET llama-server POST_BUILD
                COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check-cpu-tier-exe.sh
                        $<TARGET_FILE:llama-server> $<TARGET_FILE:ggml-cpu>
                COMMENT "checking llama-server for baseline ggml-cpu code")
        endif()
    endif()
endif()

# Link with selected libs
target_link_libraries(rampart-faiss PRIVATE ${FAISS_LIBS})

target_link_libraries(rampart-sentencepiece PRIVATE
    ${SP_LIBS}
)

# Build-time guard: every ggml-cpu symbol is renamed per ISA tier and the dispatcher
# re-exports only the two the rest of the build calls.  If an upgrade starts calling
# another one, a `-shared` link would leave it undefined and it would only surface as
# a dlopen failure at require() time -- so fail the build here instead.
# (Not on Windows: a DLL cannot link with an unresolved symbol at all, so the link
#  itself is the check; and nm sees no undefined symbols in a finished DLL.)
if(TARGET lt-ggml-cpu-tiers AND NOT WIN32)
    foreach(_m rampart-llamacpp rampart-clip)
        add_custom_command(TARGET ${_m} POST_BUILD
            COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check-cpu-tier-symbols.sh
                    $<TARGET_FILE:${_m}> $<TARGET_FILE:ggml-cpu>
            COMMENT "checking ${_m} for unforwarded ggml-cpu symbols")
    endforeach()
endif()

# clip needs only ggml (+ its deps).  Linking the full LLAMA_LIBS is safe: static
# archives contribute only referenced objects, so libllama/-common add nothing,
# while clip rides the exact same ggml set (CPU, or GPU cuda/metal) llama resolved.
target_link_libraries(rampart-clip PRIVATE
    ${LLAMA_LIBS}
    $<$<NOT:$<OR:$<PLATFORM_ID:Darwin>,$<PLATFORM_ID:Windows>>>:stdc++>
)

if(TARGET lt-ggml-cpu-tiers)
    target_sources(rampart-clip PRIVATE ${LT_GGML_CPU_TIER_SOURCES} $<TARGET_OBJECTS:lt-ggml-cpu-tiers>)
    add_dependencies(rampart-clip lt-cpu-tiers-gen)
endif()

# rampart-langtools.so is the legacy combined module; its functionality is now
# covered by the separate rampart-llamacpp / rampart-faiss / rampart-sentencepiece
# modules, so it is neither built by default (EXCLUDE_FROM_ALL) nor installed.
# Where install(TARGETS) puts a module: <prefix>/modules.  On Windows a DLL also
# has an import library (lib*.dll.a), which nothing loading the module needs:
# leave it out of the default install (component lt_implibs).
if(WIN32)
  set(LT_MODULE_INSTALL RUNTIME DESTINATION "${RP_PATH}/modules"
      ARCHIVE DESTINATION lib COMPONENT lt_implibs EXCLUDE_FROM_ALL)
else()
  set(LT_MODULE_INSTALL DESTINATION "${RP_PATH}/modules")
endif()

set(_lt_m "${RP_PATH}/modules")
if(LT_SHARED_GGML AND LT_ENABLE_GPU)
  # A CUDA build installs only its backend: modules/llamacpp-cuNN/ = libggml-cuda.so +
  # sm.list.  Replaced whole, and this variant's leftovers from the older per-variant
  # layout (rampart-llamacpp_cuNN.so / rampart-clip_cuNN.so) go: they would load a
  # llamacpp-cuNN/ that no longer holds a full llama.cpp.
  # ($ENV{DESTDIR}: install(CODE) paths are not re-rooted for a staged install)
  set(_lt_gdir "${_lt_m}/${LT_GGML_GPU_DIR_NAME}")
  install(CODE "file(REMOVE_RECURSE \"\$ENV{DESTDIR}${_lt_gdir}\")
    file(REMOVE \"\$ENV{DESTDIR}${_lt_m}/rampart-llamacpp${LT_NAME_SUFFIX}.so\" \"\$ENV{DESTDIR}${_lt_m}/rampart-clip${LT_NAME_SUFFIX}.so\")")
  install(FILES ${LT_GGML_LIBDIR}/libggml-cuda.so ${LT_GGML_LIBDIR}/sm.list DESTINATION "${_lt_gdir}")
  install(CODE "execute_process(COMMAND strip -S \"\$ENV{DESTDIR}${_lt_gdir}/libggml-cuda.so\")")
elseif(LT_SHARED_GGML)
  # The CPU build installs THE modules (unsuffixed) and the shared core,
  # modules/llamacpp/.  The core is emptied first: ggml dlopens EVERY libggml-cpu-*.so
  # in it, so a tier left over from an older install would load against the new
  # libggml-base.  Also removed: the older per-variant layout's CPU leftovers
  # (llamacpp-<suffix>/, rampart-llamacpp<_suffix>.so, rampart-clip<_suffix>.so), and
  # unsuffixed names that are still the old variant-selecting symlinks.
  set(_lt_gdir "${_lt_m}/${LT_GGML_DIR_NAME}")
  install(CODE "file(REMOVE_RECURSE \"\$ENV{DESTDIR}${_lt_gdir}\" \"\$ENV{DESTDIR}${_lt_m}/llamacpp-${SUFFIX}\")
    file(REMOVE \"\$ENV{DESTDIR}${_lt_m}/rampart-llamacpp${LT_NAME_SUFFIX}.so\" \"\$ENV{DESTDIR}${_lt_m}/rampart-clip${LT_NAME_SUFFIX}.so\")
    foreach(_l rampart-llamacpp.so rampart-clip.so)
      if(IS_SYMLINK \"\$ENV{DESTDIR}${_lt_m}/\${_l}\")
        file(REMOVE \"\$ENV{DESTDIR}${_lt_m}/\${_l}\")
      endif()
    endforeach()")
  install(TARGETS rampart-llamacpp rampart-clip ${LT_MODULE_INSTALL})
  install(DIRECTORY ${LT_GGML_LIBDIR}/ DESTINATION "${_lt_gdir}"
          USE_SOURCE_PERMISSIONS FILES_MATCHING PATTERN "*.so" PATTERN "*.so.*" PATTERN "llama-server"
          PATTERN "*.dll" PATTERN "*.exe")   # (Windows)
  install(CODE "file(GLOB _f LIST_DIRECTORIES false \"\$ENV{DESTDIR}${_lt_gdir}/*\")
    list(APPEND _f \"\$ENV{DESTDIR}${_lt_m}/rampart-llamacpp.so\" \"\$ENV{DESTDIR}${_lt_m}/rampart-clip.so\")
    foreach(_x IN LISTS _f)
      if(NOT IS_SYMLINK \"\${_x}\")
        execute_process(COMMAND strip -S \"\${_x}\")
      endif()
    endforeach()")
else()
  install(TARGETS rampart-llamacpp rampart-clip ${LT_MODULE_INSTALL})
  install(CODE "execute_process(COMMAND strip -S \"${RP_PATH}/modules/rampart-llamacpp${LT_NAME_SUFFIX}.so\")")
  install(CODE "execute_process(COMMAND strip -S \"${RP_PATH}/modules/rampart-clip${LT_NAME_SUFFIX}.so\")")
  if(LT_STATIC_SERVER)
    # static llama-server, where the shared build puts its own: modules/llamacpp/.
    # The file is removed first: on macOS, overwriting a binary in place that has
    # been run keeps a stale code signature ("Killed: 9").
    set(_lt_srv "${RP_PATH}/modules/${LT_GGML_DIR_NAME}/llama-server")
    install(CODE "file(REMOVE \"\$ENV{DESTDIR}${_lt_srv}\")")
    install(PROGRAMS $<TARGET_FILE:llama-server> DESTINATION "${RP_PATH}/modules/${LT_GGML_DIR_NAME}")
    install(CODE "execute_process(COMMAND strip -x \"\$ENV{DESTDIR}${_lt_srv}\")")
  endif()
endif()
install(TARGETS rampart-faiss ${LT_MODULE_INSTALL})
install(TARGETS rampart-sentencepiece ${LT_MODULE_INSTALL})

install(CODE "execute_process(COMMAND strip -S \"${RP_PATH}/modules/rampart-faiss${LT_NAME_SUFFIX}.so\")")
install(CODE "execute_process(COMMAND strip -S \"${RP_PATH}/modules/rampart-sentencepiece.so\")")

# rampart-models: pure-JS model downloader/locator.  Installed into modules/
# so `require('rampart-models')` works.
#
# DELIBERATELY the script ONLY -- do NOT add rampart-models-catalog.json here.
# The script carries a built-in catalog (clip/ocr/rerank + the stable embed and
# gen workhorses) so it works with no network at all.  The JSON is the fetched
# half: it turns over far faster than releases, so the script pulls it from the
# project repo, caches it under ~/.rampart/models/, and revalidates it (ETag)
# on load -- that is how a catalog we push reaches existing installs.
# Installing a copy would shadow that cache forever (a catalog beside the
# script wins -- see "The model catalog" in rampart-models.js) and freeze every
# install at its release-day model list.
install(FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/rampart-models.js"
  DESTINATION "${RP_PATH}/modules"
)

# test scripts, runnable from the install tree (e.g. rampart ${RP_PATH}/test/llamacpp-test.js)
install(FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/llamacpp-test.js"
  "${CMAKE_CURRENT_SOURCE_DIR}/faiss-test.js"
  "${CMAKE_CURRENT_SOURCE_DIR}/clip-test.js"
  DESTINATION "${RP_PATH}/test"
)
# clip-test.js's cross-modal retrieval check reads these Public-Domain photos
# from <prefix>/test/test_images/{horses,flowers}/.
install(DIRECTORY
  "${CMAKE_CURRENT_SOURCE_DIR}/test_images"
  DESTINATION "${RP_PATH}/test"
)

# ===========================================================================
# rampart-onnx : ONNX Runtime bindings. extern.cmake defines the `onnxruntime`
# IMPORTED target (+ ONNX_LIBS / ONNX_INCLUDE_DIRS / ONNXRUNTIME_LIB_DIR), the
# onnx_shim_obj object lib, and the onnxruntime_ep ExternalProject that actually
# builds libonnxruntime.so. We depend on onnxruntime_ep so a plain `make` builds
# ORT first, then links it here. Self-contained block, out of the per-dep
# plumbing above.
# ===========================================================================
if(ONNX_LIBS)
  add_library(rampart-onnx SHARED
    rampart-onnx.c
    rp-chunker.c
    rp-embed-cache.c
    # public session C ABI (rp-onnx-session.h) -- lets sibling modules run their
    # own graphs on the ORT statically linked here rather than bundling a second
    # copy (two ORTs => duplicate protobuf/abseil static init).
    rp-onnx-session.c
    $<TARGET_OBJECTS:onnx_shim_obj>
  )
  # build + merge the ORT static archives (ExternalProject) before linking,
  # plus the extensions tokenizers object (onnxext_ep -> onnxext_all.o)
  add_dependencies(rampart-onnx onnxruntime_ep onnxext_ep)
  # rampart-onnx.c only needs onnx_shim.h + rampart.h; the shim object already
  # carries the ORT headers.  The sentencepiece wrapper header is header-only
  # and used by the rp_onnx_embed_* C API to declare spm_processor_t; the
  # actual SPM symbols are dlsym'd at runtime from rampart-sentencepiece.
  target_include_directories(rampart-onnx PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/onnxruntime/wrapper
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/sentencepiece/wrapper
  )
  # ONE unsuffixed module for every flavor/tier: it contains a full static CPU
  # ORT and dlopens an OPTIONAL modules/onnx-cuNN/ runtime dir at first use
  # (absolute path via dladdr -- no $ORIGIN rpath needed for that).
  set(ONNX_RPATH "${LT_RPATH}")
  set_target_properties(rampart-onnx PROPERTIES
    SUFFIX ".so"
    PREFIX ""
    OUTPUT_NAME "rampart-onnx"
    INSTALL_RPATH "${ONNX_RPATH}"
    BUILD_RPATH   "${ONNX_RPATH}"
  )
  if(APPLE)
    # macOS equivalent of the version script: export only the module entry point
    # so the statically-linked ORT (protobuf/abseil/onnx) stays private and can't
    # clash with other modules' bundled copies.
    target_link_options(rampart-onnx PRIVATE
      "-Wl,-headerpad_max_install_names"
      "-Wl,-undefined,dynamic_lookup"
      "-Wl,-install_name,@rpath/rampart-onnx.so"
      "-Wl,-exported_symbol,_duk_open_module"
      "-Wl,-exported_symbol,_rp_module_version"
      # the C embed API (dlsym'd by rampart-sql) -- mirrors rampart-onnx.map
      "-Wl,-exported_symbol,_rp_onnx_embed_*"
      # the session C ABI (dlsym'd by rampart-ocr) -- mirrors rampart-onnx.map
      "-Wl,-exported_symbol,_rp_onnx_sess_*"
    )
  elseif(WIN32)
    # ORT is Microsoft's onnxruntime.dll (cmake/windows/onnx.cmake), whose
    # protobuf/abseil are private to it; installed beside the module, where
    # rampart's dlopen finds a module's dependencies first
    lt_win_module(rampart-onnx)
    set_target_properties(rampart-onnx PROPERTIES LINKER_LANGUAGE CXX)
    install(FILES ${LT_ORT_DLL} DESTINATION "${RP_PATH}/modules")
    install(FILES ${LT_ORT_NOTICES} DESTINATION "${RP_PATH}/modules/onnxruntime-license")
  else()
    # Localize all of statically-linked ORT's symbols (bundled protobuf/abseil/
    # onnx/...) -- export only duk_open_module -- so they don't collide via
    # RTLD_GLOBAL with other modules' bundled deps (see rampart-onnx.map).
    target_link_options(rampart-onnx PRIVATE
      "-Wl,-soname,@rpath/rampart-onnx.so"
      "-Wl,-Bsymbolic-functions"
      "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/rampart-onnx.map"
      # ORT's MLAS .S objects lack .note.GNU-stack; force a non-executable stack.
      "-Wl,-z,noexecstack"
      # Statically-linked ORT registers static-dtor exit handlers whose code lives
      # in this .so. Mark it non-unloadable so rampart's dlclose can't unmap it
      # before libc runs those handlers at exit -- otherwise __run_exit_handlers
      # jumps into freed text and segfaults (manifested on the glibc-2.17 runtime).
      "-Wl,-z,nodelete"
    )
    # relink when the export list changes
    set_property(TARGET rampart-onnx APPEND PROPERTY
      LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/rampart-onnx.map")
  endif()
  target_link_libraries(rampart-onnx PRIVATE
    ${ONNX_LIBS}
    $<$<NOT:$<OR:$<PLATFORM_ID:Darwin>,$<PLATFORM_ID:Windows>>>:stdc++>
  )
  install(TARGETS rampart-onnx ${LT_MODULE_INSTALL})
  install(CODE "execute_process(COMMAND strip -S \"${RP_PATH}/modules/rampart-onnx.so\")")
  install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/onnx-test.js"
    DESTINATION "${RP_PATH}/test")
  message(STATUS "rampart-langtools: rampart-onnx target enabled")

  # -------------------------------------------------------------------------
  # rampart-ocr : PP-OCR (detection / angle / recognition) over rampart-onnx's
  # engine.  Note what is absent: no ONNX include dirs, no ONNX_LIBS, no
  # onnxruntime_ep dependency.  This module carries NO ORT of its own -- it
  # dlopens rampart-onnx.so beside itself at require() time and calls the
  # rp_onnx_sess_* ABI (rp-onnx-session.h).  A second static ORT in the same
  # process would mean duplicate protobuf/abseil static init.
  # Built alongside rampart-onnx because it is useless without it.
  # -------------------------------------------------------------------------
  add_library(rampart-ocr SHARED
    rampart-ocr.c
    ocr-image.c
    ocr-det.c
    ocr-rec.c
    ocr-layout.c
)
  # stb_image.h (public domain) is vendored under extern/clip; ocr-image.c
  # compiles its own copy.  rampart-ocr.map keeps the resulting stbi_* symbols
  # local so they cannot bind against rampart-clip's copy of the same header.
  target_include_directories(rampart-ocr PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/clip
    ${TIFF_INCLUDE_DIRS}
  )
  # libtiff: TIFF (incl. multi-page Group 4) decoding, which stb_image lacks.
  # Statically linked -- see the note in extern.cmake for why the system copy
  # is not an option on our build or deploy targets.
  target_link_libraries(rampart-ocr PRIVATE tiff)
  add_dependencies(rampart-ocr tiff)
  set_target_properties(rampart-ocr PROPERTIES
    SUFFIX ".so"
    PREFIX ""
    OUTPUT_NAME "rampart-ocr"
    INSTALL_RPATH "${LT_RPATH}"
    BUILD_RPATH   "${LT_RPATH}"
  )
  if(APPLE)
    target_link_options(rampart-ocr PRIVATE
      "-Wl,-headerpad_max_install_names"
      "-Wl,-undefined,dynamic_lookup"
      "-Wl,-install_name,@rpath/rampart-ocr.so"
      "-Wl,-exported_symbol,_duk_open_module"
      "-Wl,-exported_symbol,_rp_module_version"
    )
  elseif(WIN32)
    # its own stb_image stays its own: a DLL resolves its references itself
    lt_win_module(rampart-ocr)
  else()
    target_link_options(rampart-ocr PRIVATE
      "-Wl,-soname,@rpath/rampart-ocr.so"
      "-Wl,-Bsymbolic-functions"
      # export only duk_open_module: keep this module's bundled stb_image out of
      # the global namespace, where rampart-clip already publishes its own copy.
      "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/rampart-ocr.map"
    )
    # relink when the export list changes
    set_property(TARGET rampart-ocr APPEND PROPERTY
      LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/rampart-ocr.map")
    target_link_libraries(rampart-ocr PRIVATE dl m)
  endif()
  install(TARGETS rampart-ocr ${LT_MODULE_INSTALL})
  install(CODE "execute_process(COMMAND strip -S \"${RP_PATH}/modules/rampart-ocr.so\")")
  install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/ocr-test.js"
    DESTINATION "${RP_PATH}/test")
  # ocr-test.js reads its pages from <prefix>/test/test_docs/ -- public-domain
  # or generated here; see test_docs/PROVENANCE.md.  (The models are downloaded
  # on demand by rampart-models, not shipped.)
  install(DIRECTORY
    "${CMAKE_CURRENT_SOURCE_DIR}/test_docs"
    DESTINATION "${RP_PATH}/test")
  message(STATUS "rampart-langtools: rampart-ocr target enabled")
elseif(ONNX_GPU)
  # GPU (cu12/cu13) flavor: no module -- install this flavor's ORT runtime dir
  # (modules/onnx-${SUFFIX}/) for the unified rampart-onnx.so to dlopen.
  # FOLLOW_SYMLINK_CHAIN installs exactly the .so -> .so.1 -> .so.1.27.0 chain;
  # providers keep their upstream names (ORT dlopens them by hardcoded name
  # from the core's own dir), which is what lets cu12 + cu13 COEXIST.
  install(CODE "file(INSTALL \"${ONNXRUNTIME_LIB_DIR}/libonnxruntime.so\"
                     DESTINATION \"${RP_PATH}/modules/${ONNX_RUNTIME_DIR_NAME}\" FOLLOW_SYMLINK_CHAIN)")
  install(FILES ${ONNX_PROVIDERS_SHARED} ${ONNX_PROVIDERS_CUDA}
          DESTINATION "${RP_PATH}/modules/${ONNX_RUNTIME_DIR_NAME}")
  install(CODE "file(WRITE \"\$ENV{DESTDIR}${RP_PATH}/modules/${ONNX_RUNTIME_DIR_NAME}/sm.list\" \"${ONNX_SM_LIST}\n\")")
  message(STATUS "rampart-langtools: rampart-onnx GPU runtime dir ${ONNX_RUNTIME_DIR_NAME} (sm: ${ONNX_SM_LIST})")
else()
  message(STATUS "rampart-langtools: rampart-onnx skipped (ONNX Runtime not built)")
endif()

