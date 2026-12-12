# The CUDA engine of a native-Windows GPU flavor (cu12, cu13): llama.cpp with
# ggml-cuda, mtmd and libcommon, plus the two C++ shims (llama generation,
# CLIP), in ONE DLL with a C interface -- langtools-engine-<flavor>.dll.
#
# Built with MSVC and nvcc, because on Windows CUDA works only with MSVC (its
# headers require _MSC_VER).  It is a separate CMake project, driven by
# cmake/windows/gpu.cmake as an ExternalProject inside a vcvars64 environment;
# the rampart modules that use it (rampart-llamacpp_<flavor>.so,
# rampart-clip_<flavor>.so) are built with llvm-mingw like the rest of
# rampart and call it only through C: llama.h, ggml*.h, mtmd*.h,
# llama_gen_shim.h, clip_shim.h and lt_engine.h.  Both use the UCRT, so memory
# may be allocated on one side and freed on the other.  One ggml for both
# modules, as on Linux.
#
# Inputs: LT_SRC (the rampart-langtools source tree), LT_FLAVOR (cu12, cu13),
# CMAKE_CUDA_ARCHITECTURES, LT_CUDA_SM_LIST (the -real archs, for the guard).

cmake_minimum_required(VERSION 3.24)
project(lt_gpu_engine C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# the C runtime as a DLL (/MD), the same UCRT the mingw side uses
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")

if(NOT LT_SRC OR NOT LT_FLAVOR)
  message(FATAL_ERROR "LT_SRC and LT_FLAVOR are required")
endif()
set(EXTERN_DIR ${LT_SRC}/extern)

# ---- llama.cpp, as extern/extern.cmake configures it, plus CUDA -------------
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CUDA ON CACHE BOOL "" FORCE)
set(GGML_CUDA_NO_VMM ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
# portable CPU code: the x86-64 baseline, as the Linux build pins it (the CPU
# backend here only runs what is not offloaded to the GPU)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
foreach(_feat SSE42 AVX AVX_VNNI AVX2 BMI2 FMA F16C AVX512 AVX512_VBMI AVX512_VNNI
              AVX512_BF16 AMX_TILE AMX_INT8 AMX_BF16)
  set(GGML_${_feat} OFF CACHE BOOL "" FORCE)
endforeach()

# Static libraries whose C API is marked __declspec(dllexport): linked whole
# into the engine DLL below, that API is what the DLL exports.
add_compile_definitions(GGML_SHARED GGML_BUILD GGML_BACKEND_SHARED GGML_BACKEND_BUILD
                        LLAMA_SHARED LLAMA_BUILD MTMD_SHARED MTMD_BUILD)
add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/w>)   # vendored code, not ours
add_subdirectory(${EXTERN_DIR}/llama.cpp ${CMAKE_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)

# lt_def(<target> <object library> <keep regex>): give <target> a .def file
# exporting the symbols <object library>'s objects define whose names match
# <keep regex> (see filter_def.cmake for why not WINDOWS_EXPORT_ALL_SYMBOLS)
function(lt_def target objlib keep)
  set(_list ${CMAKE_BINARY_DIR}/${target}-objs.txt)
  set(_def  ${CMAKE_BINARY_DIR}/${target}.def)
  file(GENERATE OUTPUT ${_list} CONTENT "$<JOIN:$<TARGET_OBJECTS:${objlib}>,\n>\n")
  add_custom_command(OUTPUT ${_def}
      COMMAND ${CMAKE_COMMAND} -DLIST=${_list} -DOUT=${_def} "-DKEEP=${keep}"
              -P ${CMAKE_CURRENT_SOURCE_DIR}/filter_def.cmake
      DEPENDS ${objlib} $<TARGET_OBJECTS:${objlib}> ${CMAKE_CURRENT_SOURCE_DIR}/filter_def.cmake
      COMMENT "exports of ${target}"
      VERBATIM)
  target_sources(${target} PRIVATE ${_def})
endfunction()

# ---- the engine DLL ---------------------------------------------------------
set(_engine langtools-engine-${LT_FLAVOR})
add_library(lt_engine_objs OBJECT
    ${EXTERN_DIR}/llamacpp/wrapper/llama_gen_shim.cc
    ${EXTERN_DIR}/clip/clip_shim.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/lt_engine.cc
)
add_library(${_engine} SHARED $<TARGET_OBJECTS:lt_engine_objs>)
# exports: the dllexport'd llama/ggml/mtmd API (from the libraries below), and
# from these sources the shims' C functions and lt_engine.h's
lt_def(${_engine} lt_engine_objs "^(lgen_|clip_|lt_|get_thread_num)")
target_link_libraries(lt_engine_objs PRIVATE llama llama-common mtmd ggml)
target_include_directories(lt_engine_objs PRIVATE
    ${EXTERN_DIR}/llama.cpp
    ${EXTERN_DIR}/llama.cpp/include
    ${EXTERN_DIR}/llama.cpp/common
    ${EXTERN_DIR}/llama.cpp/vendor
    ${EXTERN_DIR}/llama.cpp/ggml/include
    ${EXTERN_DIR}/llama.cpp/tools/mtmd
    ${EXTERN_DIR}/llamacpp/wrapper
    ${EXTERN_DIR}/clip
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_definitions(lt_engine_objs PRIVATE
    LT_ENABLE_GPU=1 "LT_CUDA_SM_LIST=\"${LT_CUDA_SM_LIST}\"" LT_ENGINE_BUILD)
# clip_shim.cpp and mtmd each compile stb_image; in one DLL, clip's copy must be
# private to its file (on Linux they are in separate modules)
set_source_files_properties(${EXTERN_DIR}/clip/clip_shim.cpp PROPERTIES
    COMPILE_DEFINITIONS STB_IMAGE_STATIC)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(lt_engine_objs PRIVATE CUDA::cudart)
# (the faiss engine is at the end of this file)

# Whole (/WHOLEARCHIVE) for the libraries whose C API the modules call
# (llama.h, mtmd*.h, ggml*.h), so every dllexport'd function is in the DLL
# whether or not the shims call it.  The backends come in through ggml's
# registry, libcommon is C++ the shims alone use.
target_link_libraries(${_engine} PRIVATE
    "$<LINK_LIBRARY:WHOLE_ARCHIVE,llama,mtmd,ggml,ggml-base>"
    llama-common ggml-cpu ggml-cuda
    CUDA::cudart)

# ---- the faiss engine: langtools-faiss-<flavor>.dll ------------------------
# faiss with its GPU indexes and its C API, for rampart-faiss_<flavor>.so,
# which uses faiss only through that C API (c_api/*.h) -- plus faiss_detect.cpp,
# which needs faiss's C++ classes and so is built here (its entry point is
# extern "C").  BLAS/LAPACK: OpenBLAS, through an MSVC import library made from
# its .def (LT_OPENBLAS_DEF); at run time the libopenblas.dll beside
# rampart.exe.  OpenMP: MSVC's (vcomp140.dll, in the VC++ redistributable).
if(LT_OPENBLAS_DEF)
  execute_process(COMMAND lib /nologo /machine:x64 /def:${LT_OPENBLAS_DEF}
                          /name:libopenblas.dll /out:${CMAKE_BINARY_DIR}/libopenblas.lib
                  RESULT_VARIABLE _ob_rc)
  if(NOT _ob_rc EQUAL 0)
    message(FATAL_ERROR "could not make the MSVC OpenBLAS import library")
  endif()
  set(BLAS_LIBRARIES   ${CMAKE_BINARY_DIR}/libopenblas.lib CACHE FILEPATH "" FORCE)
  set(LAPACK_LIBRARIES ${CMAKE_BINARY_DIR}/libopenblas.lib CACHE FILEPATH "" FORCE)

  set(FAISS_ENABLE_GPU    ON  CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_CUVS   OFF CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_C_API  ON  CACHE BOOL "" FORCE)
  set(FAISS_ENABLE_PYTHON OFF CACHE BOOL "" FORCE)
  set(BUILD_TESTING       OFF CACHE BOOL "" FORCE)
  add_subdirectory(${EXTERN_DIR}/faiss ${CMAKE_BINARY_DIR}/faiss EXCLUDE_FROM_ALL)

  set(_faiss_engine langtools-faiss-${LT_FLAVOR})
  # faiss_detect.cpp, and the C API's objects (as an object library: its own
  # target is a static library, whose objects a .def cannot be made from)
  get_target_property(_fc_srcs faiss_c SOURCES)
  get_target_property(_fc_dir  faiss_c SOURCE_DIR)
  set(_fc_abs "")
  foreach(_s ${_fc_srcs})
    if(IS_ABSOLUTE "${_s}")
      list(APPEND _fc_abs "${_s}")
    else()
      list(APPEND _fc_abs "${_fc_dir}/${_s}")
    endif()
  endforeach()
  add_library(lt_faiss_objs OBJECT ${LT_SRC}/faiss_detect.cpp ${_fc_abs})
  target_include_directories(lt_faiss_objs PRIVATE ${EXTERN_DIR}/faiss ${LT_SRC})
  target_compile_definitions(lt_faiss_objs PRIVATE LT_ENABLE_GPU=1)
  target_link_libraries(lt_faiss_objs PRIVATE faiss CUDA::cudart CUDA::cublas)
  add_library(${_faiss_engine} SHARED $<TARGET_OBJECTS:lt_faiss_objs>)
  # exports: the faiss C API (faiss_*, faiss_detect_type among them)
  lt_def(${_faiss_engine} lt_faiss_objs "^faiss_")
  target_link_libraries(${_faiss_engine} PRIVATE faiss CUDA::cudart CUDA::cublas)
endif()