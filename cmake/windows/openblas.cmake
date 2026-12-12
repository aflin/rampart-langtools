# OpenBLAS (BLAS + LAPACK) for faiss, native Windows -- included by
# cmake/windows.cmake.
#
# The same prebuilt release rampart's Windows build uses for rampart-sql
# (OpenMathLib's x64 zip, BSD-3-Clause), downloaded once at configure time and
# checked against a pinned SHA-256.  Only its headers and an import library
# are used here: at run time rampart-faiss uses the libopenblas.dll that sits
# beside rampart.exe, so keep the version in step with rampart's
# cmake/windows/openblas.cmake.
#
# Offline: set LT_OPENBLAS_ZIP to a local copy of the zip.

set(LT_OPENBLAS_VERSION 0.3.34)
set(LT_OPENBLAS_URL
    "https://github.com/OpenMathLib/OpenBLAS/releases/download/v${LT_OPENBLAS_VERSION}/OpenBLAS-${LT_OPENBLAS_VERSION}-x64.zip")
set(LT_OPENBLAS_SHA256 e9cb6134541f36c27346d5fc5995652f060fba227cebbbabcbda5a5a44d7c76b)

set(LT_OPENBLAS_ZIP "" CACHE FILEPATH "Local OpenBLAS Windows x64 zip (instead of downloading it)")

set(_ob_zip ${CMAKE_BINARY_DIR}/downloads/OpenBLAS-${LT_OPENBLAS_VERSION}-x64.zip)
set(LT_OPENBLAS_DIR ${CMAKE_BINARY_DIR}/extern/openblas)
set(_ob_stamp ${LT_OPENBLAS_DIR}/.openblas-${LT_OPENBLAS_VERSION})

if(NOT EXISTS ${_ob_stamp})
  if(LT_OPENBLAS_ZIP)
    set(_ob_zip ${LT_OPENBLAS_ZIP})
  else()
    message(STATUS "Downloading OpenBLAS ${LT_OPENBLAS_VERSION} (40 MB; headers and import library only are used)")
    file(DOWNLOAD ${LT_OPENBLAS_URL} ${_ob_zip}
         EXPECTED_HASH SHA256=${LT_OPENBLAS_SHA256}
         STATUS _ob_status TLS_VERIFY ON)
    list(GET _ob_status 0 _ob_code)
    if(NOT _ob_code EQUAL 0)
      list(GET _ob_status 1 _ob_msg)
      file(REMOVE ${_ob_zip})
      message(FATAL_ERROR "OpenBLAS download failed: ${_ob_msg}\n"
              "Download ${LT_OPENBLAS_URL} yourself and set LT_OPENBLAS_ZIP to it.")
    endif()
  endif()
  file(REMOVE_RECURSE ${LT_OPENBLAS_DIR})
  file(ARCHIVE_EXTRACT INPUT ${_ob_zip} DESTINATION ${LT_OPENBLAS_DIR}
       PATTERNS "lib/libopenblas.def" "include/*")
  # an import library made by llvm-dlltool from the release's .def
  get_filename_component(_ob_ccdir ${CMAKE_C_COMPILER} DIRECTORY)
  find_program(_ob_dlltool NAMES llvm-dlltool dlltool HINTS ${_ob_ccdir} REQUIRED NO_CACHE)
  execute_process(
    COMMAND ${_ob_dlltool} -m i386:x86-64 -D libopenblas.dll
            -d ${LT_OPENBLAS_DIR}/lib/libopenblas.def
            -l ${LT_OPENBLAS_DIR}/lib/libopenblas.dll.a
    RESULT_VARIABLE _ob_rc)
  if(NOT _ob_rc EQUAL 0)
    message(FATAL_ERROR "could not make the OpenBLAS import library (${_ob_dlltool})")
  endif()
  file(WRITE ${_ob_stamp} "OpenBLAS ${LT_OPENBLAS_VERSION}\n")
endif()

# what faiss's find_package(BLAS) / find_package(LAPACK) take as given
set(BLAS_LIBRARIES   ${LT_OPENBLAS_DIR}/lib/libopenblas.dll.a CACHE FILEPATH "BLAS (OpenBLAS)" FORCE)
set(LAPACK_LIBRARIES ${LT_OPENBLAS_DIR}/lib/libopenblas.dll.a CACHE FILEPATH "LAPACK (OpenBLAS)" FORCE)
set(LT_OPENBLAS_INCLUDE ${LT_OPENBLAS_DIR}/include)
