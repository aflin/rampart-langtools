set(EXTERN_DIR ${CMAKE_SOURCE_DIR}/extern)

# LLAMA.CPP
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

# LT_SHARED_GGML: build llama.cpp as SHARED libraries with dlopen'd ggml backends
# (upstream's release layout: BUILD_SHARED_LIBS + GGML_BACKEND_DL + GGML_CPU_ALL_VARIANTS)
# instead of linking ggml statically into every module.  ONE rampart-llamacpp.so and ONE
# rampart-clip.so then serve CPU and every CUDA runtime (like rampart-onnx.so):
#
#   modules/llamacpp/        the CPU build's llama.cpp: libggml-base, libggml, libllama,
#                            libllama-common, libmtmd, the libggml-cpu-<isa>.so tiers and
#                            llama-server.  The modules link it (RPATH $ORIGIN/llamacpp).
#   modules/llamacpp-cuNN/   a CUDA build's libggml-cuda.so + sm.list -- all a cuNN
#                            variant contributes.  Picked at runtime (lt_ggml_dl.h,
#                            ggml-rampart-cuda-pick.h): driver version + sm.list.
#
# With runtime-loaded backends the core libraries hold no CUDA code, so the CPU build's
# core serves every CUDA backend built from the same source.  The CPU ISA tiers are
# upstream's (cmake/ggml-cpu-tiers.cmake is skipped).
# Default ON for Linux x86_64 / aarch64 (where upstream has runtime CPU variants) and
# for Windows x86_64 (llvm-mingw; there the CUDA backend alone is built with MSVC, see
# cmake/windows/gpu.cmake); 32-bit ARM, macOS and FreeBSD keep the static build for now.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|aarch64|arm64")
  set(_lt_shared_default ON)
elseif(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set(_lt_shared_default ON)
else()
  set(_lt_shared_default OFF)
endif()
option(LT_SHARED_GGML "llama.cpp as shared libs + dlopen'd ggml backends (modules/llamacpp/ + llamacpp-cuNN/)" ${_lt_shared_default})
if(LT_SHARED_GGML AND APPLE)
  message(FATAL_ERROR "LT_SHARED_GGML is not supported on macOS")
endif()
# LT_STATIC_SERVER: where llama.cpp stays static (no LT_SHARED_GGML), also build a
# statically linked llama-server and install it as modules/llamacpp/llama-server --
# the same place the shared build puts its llama-server.  It carries its own copy of
# ggml (~20 MB on macOS); there is no CUDA here, so nothing large is duplicated.
# macOS and FreeBSD (x86 CPU tiers, when built, are wired into the server too:
# CMakeLists.txt).  Not on 32-bit ARM, by choice: 64-bit Pis get llama-server from the
# aarch64 Linux build, and the 32-bit-only boards (Pi Zero/1/2) can't usefully run an
# LLM; their gcc 8 is also untested with the server's C++17.
if(NOT LT_SHARED_GGML AND (APPLE OR CMAKE_SYSTEM_NAME STREQUAL "FreeBSD"))
  set(_lt_static_server_default ON)
else()
  set(_lt_static_server_default OFF)
endif()
option(LT_STATIC_SERVER "static llama.cpp: also build a static llama-server (modules/llamacpp/llama-server)" ${_lt_static_server_default})
if(LT_STATIC_SERVER AND LT_SHARED_GGML)
  message(FATAL_ERROR "LT_STATIC_SERVER is for static builds; LT_SHARED_GGML already builds llama-server")
endif()
# the core dir the modules link (every build); a GPU build installs only its backend,
# into LT_GGML_GPU_DIR_NAME
set(LT_GGML_DIR_NAME "llamacpp")
set(LT_GGML_GPU_DIR_NAME "llamacpp-${SUFFIX}")
# llama.cpp writes every library and executable to ${CMAKE_BINARY_DIR}/bin (its top
# CMakeLists sets the output directories unconditionally), so that IS the directory;
# a llamacpp -> bin (CPU build) or llamacpp-cuNN -> bin (GPU build) symlink beside the
# modules makes the build tree look like the install.
set(LT_GGML_LIBDIR ${CMAKE_BINARY_DIR}/bin)
# NOTE: LLAMA_CURL is gone -- llama.cpp dropped libcurl for its own vendored
# cpp-httplib (built from source in extern/llama.cpp/vendor), so there is nothing
# to switch off.  It has been deprecated since at least b9494, so the old
# set(LLAMA_CURL OFF) here was a no-op that only tripped llama_option_depr().

# Upstream defaults LLAMA_OPENSSL=ON (also true at b9494 -- long-standing, not new),
# so on a builder that has OpenSSL it runs find_package(OpenSSL) and links
# OpenSSL::SSL/::Crypto into libcpp-httplib.a.  We never reference libcommon's
# download.cpp, so nothing pulls that archive into our .so and no libssl appears
# in ldd -- but if that ever changed we would silently acquire a system OpenSSL 3
# runtime dependency, which the 2_17/2_28 tiers, macOS and FreeBSD cannot all
# satisfy.  Off means the trap can't spring, and skips a pointless find_package.
# (rampart does its own HTTP.)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)

# Build ggml WITHOUT OpenMP so it uses its own pthread threadpool. We run llama
# inference on a dedicated worker thread (the generation engine); macOS libomp
# misbehaves ("thread identifier invalid" / kmp assertion / Metal libdispatch
# crash) when a non-initial thread runs OpenMP parallel regions while the JS
# event-loop thread is concurrently active. ggml's native threadpool is what
# llama-server uses and is safe here. (libomp stays linked for faiss.)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)

if(NOT APPLE)
  set(GGML_CUDA ${LT_ENABLE_GPU} CACHE BOOL "" FORCE)
endif()

# Portable ARM build.  ggml defaults to GGML_NATIVE=ON -> -mcpu=native, which bakes
# the BUILD host's CPU features into the .so.  Run that on a different/older ARM
# (e.g. a Raspberry Pi) and it SIGILLs ("Illegal instruction") the instant a kernel
# uses a missing feature.  So on ARM, pin an explicit -march instead of native.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  if(NOT APPLE)
    # Linux ARM (the manylinux ovens): ALWAYS turn off native and pin a portable -march.
    # docker/build.sh sets LT_ARM_ARCH=armv8-a (baseline) for BOTH glibc tiers -- the
    # tier (2_17/2_28) is a glibc floor, NOT an ISA floor, so ggml must run on any armv8
    # (Pi 3/4 .. Orin) like the rest of the build.  Default to armv8-a if unset.  (Modern
    # ARM SIMD = ggml runtime dispatch, a separate axis -- not a raised -march here.)
    if(DEFINED ENV{LT_ARM_ARCH} AND NOT "$ENV{LT_ARM_ARCH}" STREQUAL "")
      set(LT_ARM_ARCH "$ENV{LT_ARM_ARCH}")
    else()
      set(LT_ARM_ARCH "armv8-a")
    endif()
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    if(LT_SHARED_GGML)
      # upstream's runtime-picked armv8.x CPU variants replace the one pinned -march
      # (GGML_CPU_ALL_VARIANTS refuses GGML_CPU_ARM_ARCH)
      unset(GGML_CPU_ARM_ARCH CACHE)
      message(STATUS "rampart-langtools: portable ARM build -- GGML_NATIVE off, runtime CPU variants")
    else()
      set(GGML_CPU_ARM_ARCH "${LT_ARM_ARCH}" CACHE STRING "" FORCE)
      message(STATUS "rampart-langtools: portable ARM build -- GGML_NATIVE off, -march=${LT_ARM_ARCH}")
    endif()
  else()
    # macOS: bare-metal -mcpu=native is optimal (gets i8mm), but a virtualized guest
    # (e.g. macOS in UTM) advertises i8mm it can't execute; ggml then emits +noi8mm
    # while clang still defines __ARM_FEATURE_MATMUL_INT8 -> "vmmlaq_s32 requires
    # target feature 'i8mm'".  So only override (off + explicit -march) when i8mm is
    # actually missing; otherwise leave GGML_NATIVE on.
    execute_process(
      COMMAND sysctl -n hw.optional.arm.FEAT_I8MM
      OUTPUT_VARIABLE LT_FEAT_I8MM OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(NOT LT_FEAT_I8MM STREQUAL "1")
      set(LT_ARM_ARCH "armv8.2-a")
      execute_process(COMMAND sysctl -n hw.optional.arm.FEAT_DotProd
        OUTPUT_VARIABLE LT_FEAT_DOTPROD OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      execute_process(COMMAND sysctl -n hw.optional.arm.FEAT_FP16
        OUTPUT_VARIABLE LT_FEAT_FP16 OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      if(LT_FEAT_DOTPROD STREQUAL "1")
        string(APPEND LT_ARM_ARCH "+dotprod")
      endif()
      if(LT_FEAT_FP16 STREQUAL "1")
        string(APPEND LT_ARM_ARCH "+fp16")
      endif()
      set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
      set(GGML_CPU_ARM_ARCH "${LT_ARM_ARCH}" CACHE STRING "" FORCE)
      message(STATUS "rampart-langtools: i8mm not available (virtualized CPU?); "
        "disabling GGML_NATIVE, using -march=${LT_ARM_ARCH}")
    endif()
  endif()
elseif(NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  # Linux x86: pin the BASELINE.  ggml defaults to GGML_NATIVE=ON -> -march=native,
  # which welds the BUILD HOST's instruction set into a module we ship to arbitrary
  # machines -- and it lands AVX in generic code like ggml_cpu_init, so a CPU without
  # it dies with SIGILL on the first call rather than degrading.  The floor must be a
  # decision, not an accident of whichever builder ran last.
  #
  # This target is the x86-64 baseline (SSE2 only), which runs on every x86-64 CPU
  # ever made.  Speed on modern hardware comes back at RUNTIME: cmake/ggml-cpu-tiers
  # compiles additional ISA tiers into the SAME module and picks the best one via
  # CPUID (see LT_GGML_CPU_TIERS).  So this baseline is both the floor and the
  # fallback tier -- it must stay free of every optional instruction set.
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  foreach(_feat SSE42 AVX AVX_VNNI AVX2 BMI2 FMA F16C AVX512 AVX512_VBMI AVX512_VNNI
                AVX512_BF16 AMX_TILE AMX_INT8 AMX_BF16)
    set(GGML_${_feat} OFF CACHE BOOL "" FORCE)
  endforeach()
  message(STATUS "rampart-langtools: portable x86 build -- ggml baseline is x86-64 (SSE2)")
endif()

# When llama.cpp is built as a subproject, its `common` subdirectory is OFF by
# default (it defaults to LLAMA_STANDALONE, which is OFF here). But we link
# `llama-common`/`llama-common-base`, so force it on. TOOLS/SERVER/EXAMPLES/TESTS
# stay off (subproject defaults) — we don't build them (we used to need tools/mtmd
# for an old vision experiment; that's gone, image vectors live in rampart-clip).
# Without this a fresh configure fails: "target llama-common does not exist".
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)

# Multimodal embedding (images/audio through a projector, e.g. embeddinggemma-2's
# mmproj): upstream's standalone hook adds ONLY the mtmd library (+ vendor-hash),
# no tools or CLIs, because LLAMA_BUILD_TOOLS stays off.  Linked into
# rampart-llamacpp alone (never LLAMA_LIBS: rampart-clip carries its own clip code).
# Video OFF: upstream's video path shells out to an ffmpeg binary.
set(LLAMA_BUILD_MTMD ON  CACHE BOOL "" FORCE)
set(MTMD_VIDEO       OFF CACHE BOOL "" FORCE)

# Pin CUDA architectures BEFORE adding llama.cpp (and faiss below). ggml and faiss
# each fall back to their own default arch list when CMAKE_CUDA_ARCHITECTURES is
# unset, and ggml's default leaves common GPUs (V100/T4/A100) as PTX-only. Setting
# it here forces native SASS for the GPUs we deploy to, with a PTX fallback for
# newer parts. Must precede the add_subdirectory calls so both subprojects honor it.
#
# Built with the CUDA 11.8 toolkit (/usr/local/cuda-11.8) on purpose: a CUDA 11.x
# binary runs on any driver R450+ (incl. Debian 11's stock apt 470 driver) via
# minor-version compatibility, and needs only the .so.11 runtime libs that stock apt
# already ships (Debian 12 nvidia-cuda-toolkit = 11.8). That keeps deployment to a
# plain `apt` -- which is what rampart-sql's embed() needs -- with NVIDIA's CUDA
# download as the fallback. Do NOT add sm_90: CUDA 11.8 cannot compile the Hopper
# PDL device intrinsics (see ggml-cuda/common.cuh), which breaks the build.
#   70-89      : native SASS -> V100, T4, A100, RTX30/A10/A40, RTX40/L4/L40 (incl. 3070 Ti)
#   89-virtual : PTX JIT     -> Hopper / Blackwell / future GPUs (still run, on newer drivers)
# Floor is Volta (7.0); add 60;61 for Pascal (GTX 10-series) reach, or drop 70;75 to shrink.
if(LT_ENABLE_GPU AND NOT APPLE)
  set(CMAKE_CUDA_ARCHITECTURES "70-real;75-real;80-real;86-real;89-real;89-virtual" CACHE STRING "")
  # Use ggml's plain-cudaMalloc pool (ggml_cuda_pool_leg) instead of its VMM pool.
  # ggml_cuda_pool_vmm reserves CUDA_POOL_VMM_MAX_SIZE == 32GB of *virtual address
  # space* per llama_context via cuMemAddressReserve (ggml-cuda.cu).  A discrete GPU
  # never notices; Tegra's VA aperture for those reservations is far smaller -- on an
  # Orin Nano exactly two fit (verified: a single 64GB PROT_NONE range in
  # /proc/<pid>/maps), so loading a third model -- e.g. reranker + two per-language
  # embed models -- aborted the process at ggml-cuda.cu:532 with
  # "CUDA error: out of memory" from cuMemAddressReserve.  That is address space, not
  # physical memory: the box had GBs free.
  #
  # The leg pool reserves no VA at all, and unlike the VMM pool it flushes its cached
  # buffers and retries on a real OOM instead of aborting on first failure.  Cost is a
  # slightly larger steady-state pool footprint (best-fit over up to 256 cached
  # buffers, +5% round-up per new allocation, returned only on flush) -- noise on any
  # GPU we deploy to.  FORCEd so an existing build cache can't silently keep the VMM
  # pool; to experiment with VMM again, change it here and reconfigure.
  set(GGML_CUDA_NO_VMM ON CACHE BOOL "" FORCE)
endif()

# Silence compiler warnings in the vendored subprojects (llama.cpp,
# sentencepiece, faiss — ~1400 lines of -Wsign-compare etc. at our -Wall
# that we don't maintain; noise, not signal).  Scoped save/restore so -w
# does not leak into rampart-langtools' own modules, which build with
# full warnings.  Same pattern as texis' SILENCE_VENDORED_WARNINGS.
# (-w is accepted by both gcc and clang.)
set(_LT_TP_SAVED_C_FLAGS   "${CMAKE_C_FLAGS}")
set(_LT_TP_SAVED_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
set(CMAKE_C_FLAGS   "${CMAKE_C_FLAGS} -w")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -w")

if(LT_SHARED_GGML)
  # Shared llama.cpp: every .so and llama-server go to ${LT_GGML_LIBDIR}, each finding
  # the others through RPATH $ORIGIN.  DT_RPATH (--disable-new-dtags), not RUNPATH:
  # RUNPATH is searched AFTER LD_LIBRARY_PATH, so a user's other llama.cpp build on
  # that path (same sonames, libggml-base.so.1 ...) would be picked up instead of ours.
  set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
  set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TOOLS  ON CACHE BOOL "" FORCE)   # tools/ holds llama-server; all
  set(LLAMA_BUILD_SERVER ON CACHE BOOL "" FORCE)   # EXCLUDE_FROM_ALL: built on demand
  # llama-server ships API-only: no embedded chat web UI.  Upstream's default fetches
  # a prebuilt UI from a Hugging Face bucket AT BUILD TIME, keyed by a git build number
  # our vendored tree doesn't have (it reads rampart-langtools' git instead) -- so the
  # result was no UI, or an unverified one, from a network fetch.  Off = offline,
  # reproducible builds; the full OpenAI-compatible HTTP API is unaffected.
  set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_UI        OFF CACHE BOOL "" FORCE)
  set(_LT_SAVED_SHARED_LDFLAGS "${CMAKE_SHARED_LINKER_FLAGS}")
  set(_LT_SAVED_MODULE_LDFLAGS "${CMAKE_MODULE_LINKER_FLAGS}")
  set(_LT_SAVED_EXE_LDFLAGS    "${CMAKE_EXE_LINKER_FLAGS}")
  if(WIN32)
    # PE: no RPATH (a DLL finds its neighbours in its own directory when it is loaded
    # by path, see lt_ggml_dl.h).  The DLLs get upstream's MSVC names -- llama.dll,
    # ggml-base.dll, ggml-cpu-<isa>.dll, not lib*.dll: ggml looks for its backends as
    # ggml-*.dll on Windows, and the MSVC-built ggml-cuda.dll of a CUDA build
    # (cmake/windows/gpu-engine) imports "ggml-base.dll" by that name.
    set(_LT_SAVED_SHLIB_PREFIX "${CMAKE_SHARED_LIBRARY_PREFIX}")
    set(_LT_SAVED_SHMOD_PREFIX "${CMAKE_SHARED_MODULE_PREFIX}")
    set(CMAKE_SHARED_LIBRARY_PREFIX "")
    set(CMAKE_SHARED_MODULE_PREFIX "")
  else()
  set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
  set(CMAKE_INSTALL_RPATH "\$ORIGIN")
  # -pthread explicitly: the faiss setup below FORCEs CMAKE_THREAD_LIBS_INIT "" into the
  # cache, so from the second configure on Threads::Threads links nothing -- harmless
  # for the static modules (they add -lpthread themselves), fatal for shared libs and
  # llama-server on glibc < 2.34 ("undefined reference to pthread_create").
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,--disable-new-dtags -pthread")
  set(CMAKE_MODULE_LINKER_FLAGS "${CMAKE_MODULE_LINKER_FLAGS} -Wl,--disable-new-dtags -pthread")
  set(CMAKE_EXE_LINKER_FLAGS    "${CMAKE_EXE_LINKER_FLAGS} -Wl,--disable-new-dtags -pthread")
  endif()
  message(STATUS "rampart-langtools: shared llama.cpp + dlopen'd ggml backends -> ${LT_GGML_LIBDIR}")
else()
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
  # tools/ (llama-server) configured only for LT_STATIC_SERVER; EXCLUDE_FROM_ALL, so
  # only llama-server is built (CMakeLists.txt makes rampart-llamacpp depend on it).
  # API-only, as in the shared build (see there).
  set(LLAMA_BUILD_TOOLS  ${LT_STATIC_SERVER} CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_SERVER ${LT_STATIC_SERVER} CACHE BOOL "" FORCE)
  set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_UI        OFF CACHE BOOL "" FORCE)
endif()

if(LT_SHARED_GGML AND NOT WIN32)
  # A re-vendored llama.cpp must not inherit the previous one's outputs: bin/ is
  # installed wholesale as modules/llamacpp/, so a library that changed version or
  # name would ship beside its successor (b13258 -> b13806 left libggml-base.so.1.2.0
  # next to .1.3.0), and a RENAMED libggml-cpu-<isa>.so would still be dlopen'd by
  # ggml, against the new libggml-base.  So fingerprint llama.cpp's build files and
  # empty bin/ when they change; everything in it is relinked from the (current)
  # objects.  (Not on Windows: its bin/ also receives the separately built CUDA DLLs.)
  set(_lt_fp "")
  foreach(_f CMakeLists.txt src/CMakeLists.txt ggml/CMakeLists.txt ggml/src/CMakeLists.txt
             ggml/src/ggml-cpu/CMakeLists.txt tools/server/CMakeLists.txt)
    if(EXISTS ${EXTERN_DIR}/llama.cpp/${_f})
      file(SHA256 ${EXTERN_DIR}/llama.cpp/${_f} _h)
      string(APPEND _lt_fp "${_h}")
    endif()
  endforeach()
  string(SHA256 _lt_fp "${_lt_fp}")
  set(_lt_fp_file ${CMAKE_BINARY_DIR}/.lt-llamacpp-fingerprint)
  set(_lt_fp_old "")
  if(EXISTS ${_lt_fp_file})
    file(READ ${_lt_fp_file} _lt_fp_old)
  endif()
  if(NOT _lt_fp_old STREQUAL _lt_fp)
    if(EXISTS ${LT_GGML_LIBDIR})
      message(STATUS "rampart-langtools: llama.cpp changed -- emptying ${LT_GGML_LIBDIR} (stale libraries)")
      file(REMOVE_RECURSE ${LT_GGML_LIBDIR})
    endif()
    file(WRITE ${_lt_fp_file} "${_lt_fp}")
  endif()
endif()

add_subdirectory(${EXTERN_DIR}/llama.cpp ${CMAKE_BINARY_DIR}/extern/llama.cpp EXCLUDE_FROM_ALL)

if(LT_SHARED_GGML)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  file(MAKE_DIRECTORY ${LT_GGML_LIBDIR})
  if(WIN32)
    # no symlink: ${CMAKE_BINARY_DIR}/llamacpp is a copy of bin, kept by the
    # lt_ggml_dir target (CMakeLists.txt)
    set(CMAKE_SHARED_LIBRARY_PREFIX "${_LT_SAVED_SHLIB_PREFIX}")
    set(CMAKE_SHARED_MODULE_PREFIX "${_LT_SAVED_SHMOD_PREFIX}")
    # the directory in the build tree, as a junction (needs no privilege, unlike a
    # symlink): ${CMAKE_BINARY_DIR}/llamacpp -> bin
    if(NOT LT_ENABLE_GPU AND NOT EXISTS ${CMAKE_BINARY_DIR}/${LT_GGML_DIR_NAME})
      file(TO_NATIVE_PATH "${CMAKE_BINARY_DIR}/${LT_GGML_DIR_NAME}" _lt_jn)
      file(TO_NATIVE_PATH "${LT_GGML_LIBDIR}" _lt_jt)
      execute_process(COMMAND cmd /c mklink /J "${_lt_jn}" "${_lt_jt}" OUTPUT_QUIET)
    endif()
    # The llama.cpp DLLs and llama-server use the toolchain's C++ runtime as DLLs
    # (C++ objects cross between them, so they must share one): shipped beside them.
    get_filename_component(_lt_tc_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    foreach(_d libc++.dll libunwind.dll)
      find_file(LT_RT_${_d} ${_d} PATHS "${_lt_tc_bin}/../x86_64-w64-mingw32/bin" "${_lt_tc_bin}" NO_DEFAULT_PATH REQUIRED)
      file(COPY "${LT_RT_${_d}}" DESTINATION ${LT_GGML_LIBDIR})
    endforeach()
    # The modules are linked -static (their own C++ runtime inside, as every rampart
    # module), so they do not take llama-common.dll, whose interface is C++ objects of
    # the DLLs' runtime: they link the same sources as a static library and call the
    # DLLs through the C API only (llama.h, ggml*.h, mtmd*.h).
    get_target_property(_lc_src llama-common SOURCES)
    get_target_property(_lc_dir llama-common SOURCE_DIR)
    set(_lc_abs "")
    foreach(_s IN LISTS _lc_src)
      if(IS_ABSOLUTE "${_s}")
        list(APPEND _lc_abs "${_s}")
      else()
        list(APPEND _lc_abs "${_lc_dir}/${_s}")
      endif()
    endforeach()
    add_library(lt-llama-common STATIC EXCLUDE_FROM_ALL ${_lc_abs})
    target_include_directories(lt-llama-common PRIVATE $<TARGET_PROPERTY:llama-common,INCLUDE_DIRECTORIES>)
    target_compile_definitions(lt-llama-common PRIVATE $<TARGET_PROPERTY:llama-common,COMPILE_DEFINITIONS>)
    target_compile_options(lt-llama-common PRIVATE -w)
    target_compile_features(lt-llama-common PRIVATE cxx_std_17)
    get_target_property(_lc_libs llama-common LINK_LIBRARIES)
    list(REMOVE_ITEM _lc_libs Threads::Threads)   # imported in llama.cpp's scope; the modules link pthread
    target_link_libraries(lt-llama-common PRIVATE ${_lc_libs})
  elseif(LT_ENABLE_GPU)
    file(CREATE_LINK bin ${CMAKE_BINARY_DIR}/${LT_GGML_GPU_DIR_NAME} SYMBOLIC)
  else()
    file(CREATE_LINK bin ${CMAKE_BINARY_DIR}/${LT_GGML_DIR_NAME} SYMBOLIC)
  endif()
  set(CMAKE_BUILD_WITH_INSTALL_RPATH OFF)
  unset(CMAKE_INSTALL_RPATH)
  set(CMAKE_SHARED_LINKER_FLAGS "${_LT_SAVED_SHARED_LDFLAGS}")
  set(CMAKE_MODULE_LINKER_FLAGS "${_LT_SAVED_MODULE_LDFLAGS}")
  set(CMAKE_EXE_LINKER_FLAGS    "${_LT_SAVED_EXE_LDFLAGS}")
endif()

# SENTENCEPIECE
set(SPM_ENABLE_SHARED OFF CACHE BOOL "" FORCE)
add_subdirectory(${EXTERN_DIR}/sentencepiece EXCLUDE_FROM_ALL)

# LIBTIFF -- TIFF decoding for rampart-ocr.
#
# Vendored and STATICALLY linked rather than linked against the system copy,
# because there frequently is no system copy to link: the manylinux build ovens
# carry no libtiff at all, macOS ships none in /usr/lib (TIFF lives behind the
# ImageIO framework; the only copy on our Macs came from Homebrew), and even on
# Debian -- where libtiff6 is present -- it arrives as a transitive dependency of
# desktop applications rather than as a base package, and the headers are absent
# everywhere.  Vendoring is also what makes every other module here run on a bare
# host, so this follows the same rule as ORT, faiss and llama.cpp.
#
# TIFF matters because multi-page Group 4 is a standard archive format for
# scanned documents, and stb_image has never supported it.  G3/G4, PackBits and
# LZW are built into libtiff itself, so the codecs that scans actually use need
# no external dependency; the optional third-party codecs are all disabled so
# this adds exactly one library and no transitive ones.
set(tiff-tools    OFF CACHE BOOL "" FORCE)
set(tiff-tests    OFF CACHE BOOL "" FORCE)
set(tiff-docs     OFF CACHE BOOL "" FORCE)
set(tiff-contrib  OFF CACHE BOOL "" FORCE)
set(tiff-install  OFF CACHE BOOL "" FORCE)
set(jpeg          OFF CACHE BOOL "" FORCE)   # JPEG-in-TIFF: would drag in libjpeg
set(old-jpeg      OFF CACHE BOOL "" FORCE)
set(jbig          OFF CACHE BOOL "" FORCE)
set(lzma          OFF CACHE BOOL "" FORCE)
set(zstd          OFF CACHE BOOL "" FORCE)
set(webp          OFF CACHE BOOL "" FORCE)
set(lerc          OFF CACHE BOOL "" FORCE)
set(libdeflate    OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory(${EXTERN_DIR}/libtiff ${CMAKE_BINARY_DIR}/extern/libtiff EXCLUDE_FROM_ALL)
set(TIFF_INCLUDE_DIRS
    ${EXTERN_DIR}/libtiff/libtiff
    ${CMAKE_BINARY_DIR}/extern/libtiff/libtiff)


# FAISS
set(FAISS_ENABLE_PYTHON OFF CACHE BOOL "FAISS_ENABLE_PYTHON" FORCE)

if(APPLE)

  # faiss doesn't use metal
  set(FAISS_ENABLE_GPU OFF CACHE BOOL "FAISS_ENABLE_GPU" FORCE)

  set(CMAKE_EXE_LINKER_FLAGS "-framework Accelerate" CACHE STRING "CMAKE_EXE_LINKER_FLAGS" FORCE)
  set(CMAKE_SHARED_LINKER_FLAGS "-framework Accelerate -framework Foundation" CACHE STRING "CMAKE_SHARED_LINKER_FLAGS" FORCE)
  set(BLA_VENDOR "Apple" CACHE STRING "BLA_VENDOR" FORCE)
  set(BLAS_LIBRARIES "/System/Library/Frameworks/Accelerate.framework" CACHE STRING "BLAS_LIBRARIES" FORCE)
  set(LAPACK_LIBRARIES "/System/Library/Frameworks/Accelerate.framework" CACHE STRING "LAPACK_LIBRARIES" FORCE)


  # ---- vendored libomp (LLVM 21.1.0; Apache-2.0 WITH LLVM-exception) ------
  # brew's prebuilt libomp.a is stamped at the HOST macOS version, so every
  # module linking it drew ld "built for newer macOS version than being
  # linked (11.0)" warnings — and could in principle pull in newer-than-11.0
  # symbols.  Build our own static libomp at the same 11.0 floor the modules
  # use.  Built AT CONFIGURE TIME (execute_process, cached by the EXISTS
  # check): faiss's find_package(OpenMP) runs during THIS configure and its
  # try_compiles need omp.h to already exist, so an ExternalProject would be
  # too late.  Standalone configure — openmp's CMake only supports
  # LLVM-embedded or top-level builds, not add_subdirectory; the sibling
  # extern/llvm-openmp/cmake dir is the LLVM common-cmake-utils tree the
  # standalone build expects at ../cmake.
  set(LT_LIBOMP_PREFIX  ${CMAKE_BINARY_DIR}/extern/libomp)
  set(LT_LIBOMP_A       ${LT_LIBOMP_PREFIX}/lib/libomp.a)
  set(LT_LIBOMP_INCLUDE ${LT_LIBOMP_PREFIX}/include)
  if(NOT EXISTS ${LT_LIBOMP_A})
    message(STATUS "rampart-langtools: building vendored libomp at the 11.0 floor (one-time)")
    execute_process(COMMAND ${CMAKE_COMMAND}
        -S ${EXTERN_DIR}/llvm-openmp/openmp
        -B ${CMAKE_BINARY_DIR}/extern/libomp-build
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_INSTALL_PREFIX=${LT_LIBOMP_PREFIX}
        -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0
        -DCMAKE_OSX_ARCHITECTURES=${CMAKE_SYSTEM_PROCESSOR}
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        -DLIBOMP_ENABLE_SHARED=OFF
        -DLIBOMP_INSTALL_ALIASES=OFF
        -DLIBOMP_OMPD_SUPPORT=OFF
        -DOPENMP_ENABLE_OMPT_TOOLS=OFF
        -DCMAKE_C_FLAGS=-w
        -DCMAKE_CXX_FLAGS=-w
        OUTPUT_FILE ${CMAKE_BINARY_DIR}/libomp-configure.log
        ERROR_FILE  ${CMAKE_BINARY_DIR}/libomp-configure.log
        RESULT_VARIABLE _lt_omp_rc)
    if(NOT _lt_omp_rc EQUAL 0)
      message(FATAL_ERROR "vendored libomp configure failed — see ${CMAKE_BINARY_DIR}/libomp-configure.log")
    endif()
    execute_process(COMMAND ${CMAKE_COMMAND}
        --build ${CMAKE_BINARY_DIR}/extern/libomp-build -j 8 --target install
        OUTPUT_FILE ${CMAKE_BINARY_DIR}/libomp-build.log
        ERROR_FILE  ${CMAKE_BINARY_DIR}/libomp-build.log
        RESULT_VARIABLE _lt_omp_rc)
    if(NOT _lt_omp_rc EQUAL 0 OR NOT EXISTS ${LT_LIBOMP_A})
      message(FATAL_ERROR "vendored libomp build failed — see ${CMAKE_BINARY_DIR}/libomp-build.log")
    endif()
  endif()

  set(OpenMP_omp_LIBRARY "${LT_LIBOMP_A}" CACHE STRING "OpenMP_omp_LIBRARY" FORCE)
  set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I${LT_LIBOMP_INCLUDE}" CACHE STRING "OpenMP_C_FLAGS" FORCE)
  set(OpenMP_C_LIB_NAMES "omp" CACHE STRING "OpenMP_C_LIB_NAMES" FORCE)
  set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${LT_LIBOMP_INCLUDE}" CACHE STRING "OpenMP_CXX_FLAGS" FORCE)
  set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "OpenMP_CXX_LIB_NAMES" FORCE)

else()

  #linux faiss
  set(FAISS_ENABLE_GPU ${LT_ENABLE_GPU} CACHE BOOL "FAISS_ENABLE_GPU" FORCE)
  set(env{FAISS_ENABLE_GPU} ${LT_ENABLE_GPU})

  # Pin faiss's OpenMP runtime to the one the compiler actually emits calls for.
  # faiss is the only subproject that uses OpenMP (ggml has GGML_OPENMP OFF), and
  # it runs its own find_package(OpenMP REQUIRED), exporting OpenMP::OpenMP_CXX as
  # an INTERFACE dependency we inherit when libfaiss.a is linked into
  # rampart-faiss.so.  gcc emits GOMP_* calls that MUST resolve against GNU
  # libgomp; if FindOpenMP instead latches onto a system LLVM libomp (its dev
  # symlink can sort ahead of libgomp in the default search), the module ends up
  # with BOTH runtimes -- and the mismatched libomp corrupts libstdc++ locale/TLS
  # state so std::regex inside faiss::index_factory() segfaults at the very first
  # openFactory() (only with ASLR on, which is why it hides under gdb).
  #
  # Force the GNU runtime under gcc by pre-seeding the variables FindOpenMP keys
  # off (already set => it skips its own probing); leave clang alone, since its
  # __kmpc_* calls correctly want libomp.  Mirrors LT_OMP_LIB in the top-level
  # CMakeLists, and the OpenMP pin the APPLE branch above does for libomp.a.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    find_library(LT_LIBGOMP NAMES gomp libgomp.so.1)
    if(LT_LIBGOMP)
      set(OpenMP_C_FLAGS       "-fopenmp"      CACHE STRING "" FORCE)
      set(OpenMP_CXX_FLAGS     "-fopenmp"      CACHE STRING "" FORCE)
      set(OpenMP_C_LIB_NAMES   "gomp;pthread"  CACHE STRING "" FORCE)
      set(OpenMP_CXX_LIB_NAMES "gomp;pthread"  CACHE STRING "" FORCE)
      set(OpenMP_gomp_LIBRARY  "${LT_LIBGOMP}" CACHE STRING "" FORCE)
      find_library(LT_LIBPTHREAD NAMES pthread)
      if(LT_LIBPTHREAD)
        set(OpenMP_pthread_LIBRARY "${LT_LIBPTHREAD}" CACHE STRING "" FORCE)
      endif()
      message(STATUS "rampart-langtools: pinned faiss OpenMP to GNU libgomp (${LT_LIBGOMP})")
    endif()
  endif()

  # CMAKE_CUDA_ARCHITECTURES is pinned once, earlier (before the llama.cpp/faiss
  # subdirectories), so faiss inherits the same arch list. Don't set it again here.

endif()

set(FAISS_ENABLE_C_API ON CACHE BOOL "FAISS_ENABLE_C_API" FORCE)
set(CMAKE_BUILD_TYPE "Release" CACHE STRING "CMAKE_BUILD_TYPE" FORCE)
set(THREADS_PREFER_PTHREAD_FLAG ON CACHE BOOL "THREADS_PREFER_PTHREAD_FLAG" FORCE)
set(CMAKE_HAVE_LIBC_PTHREAD ON CACHE BOOL "CMAKE_HAVE_LIBC_PTHREAD" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "BUILD_TESTING" FORCE)
set(CMAKE_THREAD_LIBS_INIT "" CACHE STRING "CMAKE_THREAD_LIBS_INIT" FORCE)

#not sure these are necessary
set(env{FAISS_ENABLE_C_API} ON)
set(env{CMAKE_BUILD_TYPE} "Release")
set(env{THREADS_PREFER_PTHREAD_FLAG} ON)
set(env{CMAKE_HAVE_LIBC_PTHREAD} ON)
set(env{BUILD_TESTING} OFF)
set(env{CMAKE_THREAD_LIBS_INIT} "")

add_subdirectory(${EXTERN_DIR}/faiss EXCLUDE_FROM_ALL)

# end of vendored subprojects — restore full warnings for our own code
set(CMAKE_C_FLAGS   "${_LT_TP_SAVED_C_FLAGS}")
set(CMAKE_CXX_FLAGS "${_LT_TP_SAVED_CXX_FLAGS}")

# the tiny wrapper for sentencepiece
add_library(spm_c_wrapper_obj OBJECT
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/sentencepiece/wrapper/spm_c_wrapper.cc
)

# C++ shim: multi-session slot-based generation engine over llama.cpp + libcommon.
# Compiled as its own object and linked into rampart-llamacpp.so (mirrors the spm
# wrapper above). C ABI in llama_gen_shim.h keeps rampart-llamacpp.c pure C.
set(LLAMA_GEN_SHIM_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/llamacpp/wrapper/llama_gen_shim.cc
)
if(APPLE)
    # Cocoa multithreaded-mode primer (Objective-C++) so Metal/Foundation are
    # thread-safe when inference runs on the dedicated thread.
    list(APPEND LLAMA_GEN_SHIM_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/extern/llamacpp/wrapper/llama_gen_macos.mm)
endif()
add_library(llama_gen_shim_obj OBJECT ${LLAMA_GEN_SHIM_SRCS})
set_target_properties(llama_gen_shim_obj PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)
target_include_directories(llama_gen_shim_obj PRIVATE
    ${EXTERN_DIR}/llama.cpp
    ${EXTERN_DIR}/llama.cpp/include
    ${EXTERN_DIR}/llama.cpp/common
    ${EXTERN_DIR}/llama.cpp/vendor        # nlohmann/json (pulled in by common/chat.h)
    ${EXTERN_DIR}/llama.cpp/ggml/include
)
add_dependencies(llama_gen_shim_obj llama-common llama ggml)
if(LT_SHARED_GGML)
  # its model load must load the dlopen'd backends first (lt_ggml_dl.h)
  target_compile_definitions(llama_gen_shim_obj PRIVATE LT_GGML_DL=1 "LT_GGML_DIR_NAME=\"${LT_GGML_DIR_NAME}\"")
endif()
# The shim includes llama.cpp's vendored jinja headers, whose unused static
# helpers trip -Wunused-function in this TU (the shim builds with full
# warnings, unlike the -w'd llama.cpp subdir). Flag accepted by gcc + clang.
target_compile_options(llama_gen_shim_obj PRIVATE -Wno-unused-function)

# ----------------------------------------------------------------------------
# ONNX RUNTIME
#
# LT_ONNX gates the whole section (module OR GPU runtime dir).  Default ON;
# forced OFF automatically when this CMake is too old for ORT's deps.  The
# 2_17-tier ovens pass -DLT_ONNX=0 explicitly: ORT 1.27 requires glibc >= 2.28
# and a newer gcc than manylinux2014 carries, so those tiers ship every module
# EXCEPT rampart-onnx (the 2_28 tier is the onnx-capable Linux tier).
#
# Unlike llama.cpp/sentencepiece/faiss, ONNX Runtime is NOT consumed via
# add_subdirectory(): its CMake is a self-contained top-level project driven by
# build.py (~80 cache vars + FetchContent deps) and is not meant to be embedded
# as a subproject. So we drive its own build out-of-tree via ExternalProject --
# this keeps the normal `cmake .. && make` workflow building ORT automatically
# (no separate prebuild step). It emits libonnxruntime.so into
# ${CMAKE_BINARY_DIR}/extern/onnxruntime/Release (same build/extern/<dep>
# location the add_subdirectory deps use), which we consume as an IMPORTED .so.
# Public headers live in the vendored source tree (flat C API dir + CPU factory).
#
# NB: the ORT build downloads its deps via FetchContent -> needs network on the
# first build, and needs CMake >= 3.28 (onnx dep floor is 3.26). It is slow
# (~30 min) the first time; ExternalProject stamps it so later builds skip it.
# ONNXRUNTIME_LIB_DIR can be overridden (-D) so alternate build trees can point
# at one already-built ORT instead of rebuilding it.
option(LT_ONNX "Build rampart-onnx (or, on GPU flavors, its ORT runtime dir)" ON)
if(LT_ONNX AND CMAKE_VERSION VERSION_LESS 3.28)
  message(STATUS "rampart-onnx: CMake ${CMAKE_VERSION} < 3.28 (ORT dep floor) -> disabled")
  set(LT_ONNX OFF)
endif()
if(NOT LT_ONNX)
  set(ONNX_LIBS "")
  set(ONNX_GPU OFF)
  message(STATUS "rampart-onnx: disabled (LT_ONNX=0)")
elseif(WIN32)
  # native Windows: Microsoft's prebuilt ONNX Runtime DLL + extensions built
  # with llvm-mingw -- see cmake/windows/onnx.cmake
  include(${CMAKE_SOURCE_DIR}/cmake/windows/onnx.cmake)
else()

include(ExternalProject)
set(ONNX_DIR ${EXTERN_DIR}/onnxruntime)
set(ONNX_INCLUDE_DIRS
    ${ONNX_DIR}/include/onnxruntime/core/session
    ${ONNX_DIR}/include/onnxruntime/core/providers/cpu
)
set(ONNXRUNTIME_LIB_DIR "${CMAKE_BINARY_DIR}/extern/onnxruntime/Release"
    CACHE PATH "Directory of the (ExternalProject-built) ONNX Runtime static archives")
# CPU flavor: two merged static archives produced by rampart-build-cpu.sh.
set(ONNX_CORE_A "${ONNXRUNTIME_LIB_DIR}/libonnxruntime_core.a")  # 10 ORT internal libs
set(ONNX_DEPS_A "${ONNXRUNTIME_LIB_DIR}/libonnxruntime_deps.a")  # abseil/onnx/protobuf/re2/...
# GPU flavor: ORT can't static-link the CUDA EP (it's a dlopen'd shared provider),
# so rampart-build-cuda.sh does a SHARED build emitting these three. libonnxruntime.so
# carries soname libonnxruntime.so.1 (-> .so.1.27.0); the module DT_NEEDs that and
# finds it + the providers beside itself via $ORIGIN rpath (set in CMakeLists).
set(ONNX_SHARED_LIB       "${ONNXRUNTIME_LIB_DIR}/libonnxruntime.so")
set(ONNX_PROVIDERS_SHARED "${ONNXRUNTIME_LIB_DIR}/libonnxruntime_providers_shared.so")
set(ONNX_PROVIDERS_CUDA   "${ONNXRUNTIME_LIB_DIR}/libonnxruntime_providers_cuda.so")

# rampart-onnx GPU flavor gate. ORT 1.27's CUDA EP requires CUDA >= 12.0, so a cu11
# (CUDA 11.8) build can't use it -- onnx there falls back to the static CPU EP. Only
# engage the GPU EP on a GPU build with a CUDA-12+ toolkit (or when the version is
# not yet known, which is the cu12/cu13 ovens' case at this point).
set(ONNX_GPU OFF)
if(LT_ENABLE_GPU AND NOT APPLE)
  # Resolve the CUDA toolkit version robustly. CMAKE_CUDA_COMPILER_VERSION is set by
  # enable_language(CUDA) -- but that ran inside the llama.cpp add_subdirectory() (a
  # child scope), so it does NOT propagate back up here. Relying on it left the var
  # empty on a native CUDA-11 build (e.g. firefly, CUDA 11.8 nvcc at /usr/bin), which
  # fell through to ONNX_GPU=ON and made ORT try to build its CUDA EP with a dangling
  # /usr/local/cuda/bin/nvcc. CMAKE_CUDA_COMPILER (a *cache* var) IS visible here, so
  # query it directly. The cu12/cu13 ovens land on 12.x/13.x this way and stay GPU.
  set(_onnx_cuda_ver "${CMAKE_CUDA_COMPILER_VERSION}")
  if(NOT _onnx_cuda_ver AND CMAKE_CUDA_COMPILER)
    execute_process(
      COMMAND "${CMAKE_CUDA_COMPILER}" --version
      OUTPUT_VARIABLE _onnx_nvcc_out ERROR_QUIET)
    if(_onnx_nvcc_out MATCHES "release ([0-9]+\\.[0-9]+)")
      set(_onnx_cuda_ver "${CMAKE_MATCH_1}")
    endif()
  endif()
  if(_onnx_cuda_ver AND _onnx_cuda_ver VERSION_LESS 12.0)
    message(WARNING
      "rampart-onnx: CUDA ${_onnx_cuda_ver} is < 12 -- ORT 1.27's CUDA execution "
      "provider requires CUDA >= 12, so the GPU onnx runtime will NOT be built. "
      "rampart-onnx will still be built as a CPU-only module (embed/rerank run on "
      "the CPU). llama.cpp/faiss keep their CUDA ${_onnx_cuda_ver} GPU support; only "
      "onnx GPU acceleration is unavailable at this toolkit version. Build with a "
      "CUDA >= 12 toolkit to get the GPU onnx runtime.")
  elseif(NOT _onnx_cuda_ver)
    message(WARNING
      "rampart-onnx: no CUDA toolkit version could be resolved -- the GPU onnx "
      "runtime will NOT be built. rampart-onnx will still be built as a CPU-only "
      "module.")
  else()
    message(STATUS "rampart-onnx: CUDA ${_onnx_cuda_ver} >= 12 -> onnx builds the GPU EP")
    set(ONNX_GPU ON)
  endif()
endif()

if(ONNX_GPU)
  # Match the arch coverage the ggml/faiss GPU build uses: build-in-oven.sh pins
  # CMAKE_CUDA_ARCHITECTURES per variant (cu12 x86 = 80;86;89;90;100;120;120-virtual),
  # and we inherit it so onnx stays in sync with llama.cpp/faiss. ORT normalizes
  # Blackwell to the arch-specific form itself (adds 100a/120a in
  # cuda_configuration.cmake), so no pre-rewrite is needed here. Fallback = Ada-only.
  # NB: ORT recompiles its kernel set per -real arch, so the full fleet is a MUCH
  # longer build (multi-hour) than a single arch -- narrow with -DONNX_CUDA_ARCH=... to
  # iterate (e.g. just "89-real;89-virtual" for an Ada-only test box).
  if(CMAKE_CUDA_ARCHITECTURES)
    set(_onnx_arch_default "${CMAKE_CUDA_ARCHITECTURES}")
  else()
    set(_onnx_arch_default "89-real;89-virtual")
  endif()
  set(ONNX_CUDA_ARCH "${_onnx_arch_default}" CACHE STRING "CUDA archs for the ORT CUDA EP")
  # FULL CUDA EP by default (complete kernel set -> transformers actually run on GPU).
  # Needs cuDNN at build time; the cu12/cu13 ovens install it (Dockerfile.cuda
  # CUDNN_PKGS) at CUDNN_HOME=/usr. Set ONNX_CUDA_MINIMAL=1 for a cuBLAS-only EP with
  # no cuDNN (smaller; but most transformer ops fall back to CPU -> little GPU gain).
  set(ONNX_CUDA_MINIMAL "0"   CACHE STRING "Build the ORT CUDA EP without cuDNN when 1")
  set(ONNX_CUDNN_HOME   "/usr" CACHE PATH   "cuDNN root for the full ORT CUDA EP")
  # ORT CUDA build parallelism. Its cutlass kernels (flash-attn, quantized GEMM) are
  # memory-monsters, and each nvcc compiles one .cu for EVERY -real arch at once -- so
  # memory ~ parallel x arches. sm_89 (1 arch) was fine at 8; the 6-arch fleet at 8
  # OOM-locked a 15 GB host. Default 2 is safe for the fleet on ~16 GB; raise via
  # -DONNX_CUDA_PARALLEL=N on a big-RAM builder. (Outer langtools -j is unaffected.)
  set(ONNX_CUDA_PARALLEL "1" CACHE STRING "ORT CUDA build --parallel (memory ~ parallel x arches; measured: 15GB box needs 1 for a fleet, 2 spikes into swap, 8 locks. Raise via -D on a big-RAM builder.)")
  # Transport the arch list comma-separated: a ';' would be split by CMake list
  # semantics inside `-E env`, corrupting the var. The script converts ',' -> ';'.
  string(REPLACE ";" "," ONNX_CUDA_ARCH_CSV "${ONNX_CUDA_ARCH}")
  set(ONNX_BUILD_CMD ${CMAKE_COMMAND} -E env
        "ONNX_CUDA_ARCH=${ONNX_CUDA_ARCH_CSV}"
        "ONNX_CUDA_MINIMAL=${ONNX_CUDA_MINIMAL}"
        "CUDNN_HOME=${ONNX_CUDNN_HOME}"
        "ONNX_CUDA_PARALLEL=${ONNX_CUDA_PARALLEL}"
        sh ${ONNX_DIR}/rampart-build-cuda.sh ${CMAKE_BINARY_DIR}/extern/onnxruntime)
  set(ONNX_BYPRODUCTS ${ONNX_SHARED_LIB} ${ONNX_PROVIDERS_SHARED} ${ONNX_PROVIDERS_CUDA})
else()
  set(ONNX_BUILD_CMD sh ${ONNX_DIR}/rampart-build-cpu.sh ${CMAKE_BINARY_DIR}/extern/onnxruntime)
  set(ONNX_BYPRODUCTS ${ONNX_CORE_A} ${ONNX_DEPS_A})
endif()

# Drive ORT's own build.sh (via the cpu/cuda wrapper) as an external build.
# CONFIGURE/UPDATE/PATCH/INSTALL are no-ops. BUILD_BYPRODUCTS lets Ninja/Make track them.
ExternalProject_Add(onnxruntime_ep
    SOURCE_DIR          ${ONNX_DIR}
    DOWNLOAD_COMMAND    ""
    UPDATE_COMMAND      ""
    PATCH_COMMAND       ""
    CONFIGURE_COMMAND   ""
    BINARY_DIR          ${CMAKE_BINARY_DIR}/extern/onnxruntime
    BUILD_COMMAND       ${ONNX_BUILD_CMD}
    INSTALL_COMMAND     ""
    BUILD_BYPRODUCTS    ${ONNX_BYPRODUCTS}
    USES_TERMINAL_BUILD ON
)

# --------------------------------------------------------------------------
# ONNX RUNTIME EXTENSIONS (tokenizers)
# --------------------------------------------------------------------------
# Robust C++ tokenizers replacing the JS wordpiece + the rampart-sentencepiece
# callout: WordPiece via extensions' BertTokenizer C++ class (used directly),
# SentencePiece/BPE via the Ortx C API (OrtxCreateTokenizer). Built static +
# CPU-only (tokenization never touches the GPU, so identical in every flavor)
# and folded into ONE relocatable object with its bundled protobuf/re2 symbols
# LOCALIZED, so they don't collide with ORT's copies at link time (ORT's
# libonnxruntime_deps.a bundles the same libs -- ~1655 overlapping symbols).
# See rampart-build-ext.sh for the ld -r + objcopy --localize-symbols step.
set(ONNXEXT_DIR ${EXTERN_DIR}/onnxruntime-extensions)
set(ONNXEXT_OBJ "${CMAKE_BINARY_DIR}/extern/onnxruntime-extensions/onnxext_all.o"
    CACHE FILEPATH "The (ExternalProject-built) combined+localized extensions object")
set(ONNXEXT_INCLUDE_DIRS
    ${ONNXEXT_DIR}/include
    ${ONNXEXT_DIR}/operators/tokenizer
    ${ONNXEXT_DIR}/base
)
# protobuf per flavor: CPU statically links ORT's FULL protobuf into the module
# (ext must NOT add a second copy -> double static-init SIGSEGV; sentencepiece
# binds to ORT's); GPU links the SHARED libonnxruntime.so.1 whose protobuf is
# hidden, so ext must carry its own protobuf-lite.
if(ONNX_GPU)
  set(ONNXEXT_BUNDLE_PB "1")
else()
  set(ONNXEXT_BUNDLE_PB "0")
endif()
if(NOT ONNX_GPU)
ExternalProject_Add(onnxext_ep
    SOURCE_DIR          ${ONNXEXT_DIR}
    DOWNLOAD_COMMAND    ""
    UPDATE_COMMAND      ""
    PATCH_COMMAND       ""
    CONFIGURE_COMMAND   ""
    BINARY_DIR          ${CMAKE_BINARY_DIR}/extern/onnxruntime-extensions
    BUILD_COMMAND       ${CMAKE_COMMAND} -E env "ONNXEXT_BUNDLE_PROTOBUF=${ONNXEXT_BUNDLE_PB}"
                        sh ${ONNXEXT_DIR}/rampart-build-ext.sh ${CMAKE_BINARY_DIR}/extern/onnxruntime-extensions
    INSTALL_COMMAND     ""
    BUILD_BYPRODUCTS    ${ONNXEXT_OBJ}
    USES_TERMINAL_BUILD ON
)
endif()  # NOT ONNX_GPU: extensions build (module-only dependency)

if(ONNX_GPU)
  # UNIFIED-MODULE SCHEME: a GPU (cu12/cu13) build no longer produces a
  # rampart-onnx module at all.  The ONE rampart-onnx.so (built by the cpu
  # flavors, static CPU ORT inside) dlopens this flavor's runtime at first use
  # if it finds modules/onnx-${SUFFIX}/ beside itself (see onnx_shim.cc's
  # selection ladder: env override > driver version > sm.list > built-in CPU).
  # So here we only build the shared ORT core + CUDA providers and install
  # them, with upstream filenames intact (ORT dlopens the providers by
  # hardcoded name from the core's own dir), into the flavor subdir --
  # which is what lets cu12 and cu13 COEXIST in one modules/ directory.
  set(ONNX_LIBS "")
  set(ONNX_RUNTIME_DIR_NAME "onnx-${SUFFIX}")
  # sm.list: the -real arches baked into this runtime's CUDA kernels; the
  # selection ladder prefers a runtime whose list contains the device's exact
  # compute capability (miss = demoted, not rejected: ORT's PTX may JIT).
  # (Install rules for the runtime dir live in CMakeLists.txt -- RP_PATH is
  # not known yet when this file is included.)
  set(_sm_entries "")
  foreach(_a IN LISTS ONNX_CUDA_ARCH)
    string(REGEX REPLACE "-real$" "" _a2 "${_a}")
    if(NOT _a2 MATCHES "-virtual$")
      string(REGEX REPLACE "[^0-9]" "" _a3 "${_a2}")   # 120a -> 120
      if(_a3)
        list(APPEND _sm_entries "${_a3}")
      endif()
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _sm_entries)
  string(REPLACE ";" " " ONNX_SM_LIST "${_sm_entries}")
  message(STATUS "rampart-onnx: GPU flavor -> runtime dir ${ONNX_RUNTIME_DIR_NAME} (sm: ${ONNX_SM_LIST}); the module itself comes from the cpu flavor")
else()
  # CPU: ORT is statically linked into rampart-onnx.so -- no runtime libonnxruntime.so,
  # nothing extra to install/rpath. --whole-archive the core so its CPU provider/kernel
  # static initializers survive; deps archive is normal-linked. -Bsymbolic-functions
  # (top-level) keeps ORT's bundled protobuf/abseil from clashing with other modules'.
  if(APPLE)
    # Apple ld: -force_load,<archive> == --whole-archive for one archive; no librt.
    # CoreML is NOT built (rampart-build-cpu.sh no longer passes --use_coreml -- it
    # buys nothing on macOS and blocks the older-SDK x86 build; see the note there).
    # The framework links are kept but inert: linking an unused framework is just a
    # harmless load command, and it avoids a mac-only relink surprise if any Foundation
    # symbol is pulled in. Drop them once a mac build confirms nothing references them.
    set(ONNX_LIBS
        "-Wl,-force_load,${ONNX_CORE_A}"
        ${ONNX_DEPS_A}
        ${ONNXEXT_OBJ}
        "-framework CoreML"
        "-framework Foundation"
        -ldl -lpthread
    )
  else()
    set(ONNX_LIBS
        -Wl,--whole-archive ${ONNX_CORE_A} -Wl,--no-whole-archive
        ${ONNX_DEPS_A}
        ${ONNXEXT_OBJ}
        -ldl -lrt -lpthread
    )
  endif()
endif()

# C++ shim fronting the ORT C API (keeps rampart-onnx.c pure C). The vendored ORT
# headers exist at configure time, so this compiles without waiting on the ORT
# build; only the final rampart-onnx link needs libonnxruntime.so. Mirrors
# llama_gen_shim_obj.
if(NOT ONNX_GPU)
add_library(onnx_shim_obj OBJECT
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/onnxruntime/wrapper/onnx_shim.cc)
set_target_properties(onnx_shim_obj PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(onnx_shim_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/onnxruntime/wrapper
    ${ONNX_INCLUDE_DIRS}
    ${ONNXEXT_INCLUDE_DIRS}
)
# Extensions' bert_tokenizer.hpp transitively includes onnxruntime_c_api.h; it
# resolves to OUR vendored 1.27 header (ONNX_INCLUDE_DIRS, listed first) -- the
# C API is backward-compatible and the BertTokenizer class layout is ORT-version
# independent (no OrtApi types in its members).
target_compile_definitions(onnx_shim_obj PRIVATE RAMPART_ONNX_EXT=1)
# The shim includes onnxruntime-extensions' vendored headers (ustring.h,
# custom_op_lite.h) which trip clang-only warnings in this full-warnings TU
# (the ext build itself is -w'd). -Wunused-private-field is clang-only,
# hence the guard.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(onnx_shim_obj PRIVATE
        -Wno-pessimizing-move -Wno-unused-private-field)
endif()
endif()  # NOT ONNX_GPU: extensions + shim + module link libs (cpu flavors only)
endif()  # LT_ONNX
