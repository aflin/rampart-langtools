# The CUDA side of a native-Windows GPU flavor (cu12, cu13), built with MSVC and
# nvcc: on Windows CUDA works only with MSVC (its headers require _MSC_VER).
#
#   bin/ggml-cuda.dll            ggml's CUDA backend, installed with sm.list as
#                                modules/llamacpp-<flavor>/ -- all a CUDA build
#                                adds to llama.cpp, as on Linux (extern/extern.cmake)
#   langtools-faiss-<flavor>.dll faiss with its GPU indexes and its C API
#
# The rest of llama.cpp (modules/llamacpp/: llama.dll, ggml.dll, ggml-base.dll,
# ..., the CPU backends, llama-server) and the modules come from the CPU build,
# made with llvm-mingw like all of rampart.  ggml loads its backends at run time
# through a C interface (ggml-backend-impl.h), so the MSVC-built ggml-cuda.dll
# plugs into that core: it imports ggml-base.dll by name, and gets the one
# already in the process.  Both sides use the UCRT.  It must be built from the
# same source tree as the core (same backend interface).
#
# This is a separate CMake project, driven by cmake/windows/gpu.cmake as an
# ExternalProject inside a vcvars64 environment.
#
# Inputs: LT_SRC (the rampart-langtools source tree), LT_FLAVOR (cu12, cu13),
# CMAKE_CUDA_ARCHITECTURES.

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

# ---- ggml's CUDA backend, from llama.cpp configured as extern/extern.cmake
# configures it (LT_SHARED_GGML): shared libraries, backends loaded at run time.
# Only ggml-cuda (and ggml-base.dll, which it links) is built: the subdirectory
# is EXCLUDE_FROM_ALL.
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CUDA ON CACHE BOOL "" FORCE)
set(GGML_CUDA_NO_VMM ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)

add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/w>)   # vendored code, not ours
add_subdirectory(${EXTERN_DIR}/llama.cpp ${CMAKE_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)   # faiss, below, stays static
add_custom_target(lt_ggml_cuda ALL)
add_dependencies(lt_ggml_cuda ggml-cuda)
find_package(CUDAToolkit REQUIRED)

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