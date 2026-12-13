# rampart-onnx on native Windows -- included by extern/extern.cmake in place of
# its ONNX Runtime section (LT_ONNX on, WIN32).  Defines what that section
# defines for the rest of the build: ONNX_LIBS, ONNX_GPU, ONNX_INCLUDE_DIRS,
# the onnx_shim_obj object library, and the onnxruntime_ep / onnxext_ep
# targets rampart-onnx depends on.
#
# ONNX Runtime: Microsoft's official build (onnxruntime-win-x64, MSVC, C API),
# not built from source -- ORT builds only with MSVC on Windows.  The module
# uses nothing but ORT's C API, so the compiler difference does not matter.
# It links onnxruntime.dll through the release's import library (lld reads
# MSVC import libraries), and the DLL is installed beside the module in
# modules/: rampart's dlopen() looks in a module's own directory first, so this
# copy is the one used even though Windows ships an older onnxruntime.dll in
# System32.  Like any MSVC build it needs the Visual C++ 2015-2022
# redistributable.  Downloaded once at configure time, pinned by SHA-256; set
# LT_ORT_ZIP to a local copy to build offline.  CPU execution provider only.
#
# onnxruntime-extensions (the tokenizers): built from the vendored source with
# llvm-mingw, static, from the vendored dependencies (no download).  It carries
# its own protobuf-lite, as in the Linux GPU flavor: ORT is a separate DLL whose
# protobuf is private to it, so nothing else in the module provides one.

include(ExternalProject)

set(LT_ORT_VERSION 1.27.0)    # keep in step with the vendored headers (extern/onnxruntime)
set(LT_ORT_URL
    "https://github.com/microsoft/onnxruntime/releases/download/v${LT_ORT_VERSION}/onnxruntime-win-x64-${LT_ORT_VERSION}.zip")
set(LT_ORT_SHA256 c5c81710938e68079ff1a192b04897faabe4b43830d48f39f27ecd4e16138bfc)
set(LT_ORT_ZIP "" CACHE FILEPATH "Local onnxruntime-win-x64 zip (instead of downloading it)")

set(_ort_zip ${CMAKE_BINARY_DIR}/downloads/onnxruntime-win-x64-${LT_ORT_VERSION}.zip)
set(LT_ORT_DIR ${CMAKE_BINARY_DIR}/extern/onnxruntime-win)
set(_ort_stamp ${LT_ORT_DIR}/.onnxruntime-${LT_ORT_VERSION})
set(_ort_top onnxruntime-win-x64-${LT_ORT_VERSION})

if(NOT EXISTS ${_ort_stamp})
  if(LT_ORT_ZIP)
    set(_ort_zip ${LT_ORT_ZIP})
  else()
    message(STATUS "Downloading ONNX Runtime ${LT_ORT_VERSION} for Windows (77 MB)")
    file(DOWNLOAD ${LT_ORT_URL} ${_ort_zip}
         EXPECTED_HASH SHA256=${LT_ORT_SHA256}
         STATUS _ort_status TLS_VERIFY ON)
    list(GET _ort_status 0 _ort_code)
    if(NOT _ort_code EQUAL 0)
      list(GET _ort_status 1 _ort_msg)
      file(REMOVE ${_ort_zip})
      message(FATAL_ERROR "ONNX Runtime download failed: ${_ort_msg}\n"
              "Download ${LT_ORT_URL} yourself and set LT_ORT_ZIP to it.")
    endif()
  endif()
  file(REMOVE_RECURSE ${LT_ORT_DIR})
  file(ARCHIVE_EXTRACT INPUT ${_ort_zip} DESTINATION ${LT_ORT_DIR}
       PATTERNS "${_ort_top}/lib/onnxruntime.dll" "${_ort_top}/lib/onnxruntime.lib"
                "${_ort_top}/LICENSE" "${_ort_top}/ThirdPartyNotices.txt")
  file(WRITE ${_ort_stamp} "ONNX Runtime ${LT_ORT_VERSION}\n")
endif()
set(LT_ORT_DLL    ${LT_ORT_DIR}/${_ort_top}/lib/onnxruntime.dll)
set(LT_ORT_IMPLIB ${LT_ORT_DIR}/${_ort_top}/lib/onnxruntime.lib)
set(LT_ORT_NOTICES ${LT_ORT_DIR}/${_ort_top}/LICENSE ${LT_ORT_DIR}/${_ort_top}/ThirdPartyNotices.txt)
# beside the modules in the build tree too, so the tests can load rampart-onnx there
file(COPY ${LT_ORT_DLL} DESTINATION ${CMAKE_BINARY_DIR})

set(ONNX_DIR ${EXTERN_DIR}/onnxruntime)
set(ONNX_INCLUDE_DIRS
    ${ONNX_DIR}/include/onnxruntime/core/session
    ${ONNX_DIR}/include/onnxruntime/core/providers/cpu
)
set(ONNX_GPU OFF)
# nothing to build: ORT is prebuilt (rampart-onnx depends on this name)
add_custom_target(onnxruntime_ep)

# ---- onnxruntime-extensions ------------------------------------------------
set(ONNXEXT_DIR ${EXTERN_DIR}/onnxruntime-extensions)
set(_ext_build ${CMAKE_BINARY_DIR}/extern/onnxruntime-extensions)
set(_deps ${EXTERN_DIR}/onnxruntime-deps)
set(ONNXEXT_INCLUDE_DIRS
    ${ONNXEXT_DIR}/include
    ${ONNXEXT_DIR}/operators/tokenizer
    ${ONNXEXT_DIR}/base
)
# the ORT C/C++ API headers, flat, as extensions expects a package to have them
# (from the vendored ORT source: the same version the module is built against)
file(GLOB _ort_hdrs ${ONNX_DIR}/include/onnxruntime/core/session/*.h)
file(COPY ${_ort_hdrs} DESTINATION ${_ext_build}-ortpkg/include)
file(MAKE_DIRECTORY ${_ext_build}-ortpkg/lib)

set(ONNXEXT_ARCHIVES
    ${_ext_build}/lib/libortcustomops.a
    ${_ext_build}/lib/libocos_operators.a
    ${_ext_build}/lib/libnoexcep_operators.a
    ${_ext_build}/_deps/spm-build/src/libsentencepiece.a
    ${_ext_build}/_deps/googlere2-build/libre2.a
    ${_ext_build}/_deps/protobuf-build/libprotobuf-lite.a
)
ExternalProject_Add(onnxext_ep
    SOURCE_DIR          ${ONNXEXT_DIR}
    BINARY_DIR          ${_ext_build}
    DOWNLOAD_COMMAND    ""
    UPDATE_COMMAND      ""
    PATCH_COMMAND       ""
    INSTALL_COMMAND     ""
    CMAKE_GENERATOR     ${CMAKE_GENERATOR}
    CMAKE_ARGS
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -DCMAKE_C_FLAGS=-w -DCMAKE_CXX_FLAGS=-w
        -DFETCHCONTENT_FULLY_DISCONNECTED=ON
        -DFETCHCONTENT_SOURCE_DIR_PROTOBUF=${_deps}/ext/protobuf
        -DFETCHCONTENT_SOURCE_DIR_SPM=${_deps}/ext/spm
        -DFETCHCONTENT_SOURCE_DIR_GOOGLERE2=${_deps}/ext/googlere2
        -DFETCHCONTENT_SOURCE_DIR_GSL=${_deps}/ext/gsl
        -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=${_deps}/ort/nlohmann_json
        -DONNXRUNTIME_PKG_DIR=${_ext_build}-ortpkg
        -DOCOS_ENABLE_C_API=ON
        -DOCOS_ENABLE_BERT_TOKENIZER=ON
        -DOCOS_ENABLE_WORDPIECE_TOKENIZER=ON
        -DOCOS_ENABLE_SPM_TOKENIZER=ON
        -DOCOS_ENABLE_GPT2_TOKENIZER=ON
        -DOCOS_ENABLE_TRIE_TOKENIZER=OFF
        -DOCOS_ENABLE_BLINGFIRE=OFF
        -DOCOS_ENABLE_VISION=OFF -DOCOS_ENABLE_AUDIO=OFF
        -DOCOS_ENABLE_DLIB=OFF -DOCOS_ENABLE_MATH=OFF
        -DOCOS_ENABLE_CV2=OFF -DOCOS_ENABLE_OPENCV_CODECS=OFF
        -DOCOS_USE_CUDA=OFF -DOCOS_ENABLE_PYTHON=OFF -DOCOS_ENABLE_CTEST=OFF
        -DOCOS_BUILD_SHARED_LIB=OFF -DOCOS_ENABLE_STATIC_LIB=ON
    BUILD_BYPRODUCTS    ${ONNXEXT_ARCHIVES}
    USES_TERMINAL_BUILD ON
)

# whole: as the Linux build merges them (ld -r --whole-archive), so no
# tokenizer registration is left behind
set(ONNX_LIBS
    -Wl,--whole-archive ${ONNXEXT_ARCHIVES} -Wl,--no-whole-archive
    ${LT_ORT_IMPLIB}
)

# the C++ shim fronting the ORT C API (see extern.cmake): through rampart's
# compat layer here (dlfcn.h, pthread, stat; rpc_wide_path for model paths)
add_library(onnx_shim_obj OBJECT
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/onnxruntime/wrapper/onnx_shim.cc)
set_target_properties(onnx_shim_obj PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(onnx_shim_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/onnxruntime/wrapper
    ${ONNX_INCLUDE_DIRS}
    ${ONNXEXT_INCLUDE_DIRS}
    ${RP_COMPAT_INC}
)
target_compile_definitions(onnx_shim_obj PRIVATE RAMPART_ONNX_EXT=1)
if(RP_COMPAT_CXX)
  target_compile_options(onnx_shim_obj PRIVATE "SHELL:-include \"${RP_COMPAT_CXX}\"" -DRP_CXX_MMAP_ONLY)
endif()
# (-Wno-macro-redefined: ORT's header defines the SAL annotations itself when
#  not built by MSVC; mingw's headers already have them)
target_compile_options(onnx_shim_obj PRIVATE
    -Wno-pessimizing-move -Wno-unused-private-field -Wno-macro-redefined)
