# windows.cmake -- native Windows build of the langtools modules (llvm-mingw:
# clang with the UCRT; no MSYS2/Cygwin), matching rampart's own Windows build.
#
# Included by CMakeLists.txt before extern/extern.cmake.  From a shell with
# llvm-mingw, CMake and Ninja on PATH, and an installed rampart on PATH:
#
#   cmake -S . -B build-win -G Ninja
#   cmake --build build-win
#   cmake --install build-win        # into the installed rampart's modules
#
# As on Linux, macOS and FreeBSD, the modules build against and install into
# the rampart found on PATH.
# How a module meets rampart here, compared with Linux:
#   * a DLL cannot leave rampart's API unresolved for the loader to find in
#     the executable: it links rampart.exe's import library (librampart.dll.a);
#   * POSIX calls (open, mmap, dlopen, ...) go through rampart's compat layer
#     (src/compat/win), so its headers are searched and rp_compat.h is
#     force-included into the C sources, as for rampart's own modules;
#   * the ELF link options (-soname, -Bsymbolic-functions, --exclude-libs,
#     version scripts) have no PE equivalent and are not needed: a DLL binds
#     its own references at link time, and other modules do not interpose.
#
# RP_PATH is rampart's process.installPath, and where `cmake --install` puts
# the modules.  It defaults to the rampart on PATH; set it only to build for
# another rampart: an install prefix, or the build-win directory of a rampart
# build tree (then the headers come from its source tree, as
# rampart-cmodule.js finds them, and the modules install into that tree).

if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
  message(WARNING "rampart-langtools on Windows is built with llvm-mingw (clang); "
                  "${CMAKE_C_COMPILER_ID} is untested")
endif()

# Windows 10 API level, everywhere: rampart's compat layer assumes it, and
# llama.cpp's vendored cpp-httplib refuses anything older
add_compile_definitions(_WIN32_WINNT=0x0A00)

# rampart-onnx/-ocr: Microsoft's prebuilt ONNX Runtime DLL (ORT builds only
# with MSVC on Windows) -- see cmake/windows/onnx.cmake
# The per-ISA ggml-cpu tiers (cmake/ggml-cpu-tiers.cmake) work here too: the
# COFF linker has no `ld -r`, so namespace-tier.sh renames each object of a tier
# and bundles them as an archive (run under Git for Windows' sh).

# ---- rampart's headers, compat layer and import library --------------------
# resolved here rather than in CMakeLists.txt: extern.cmake (included before
# that) already needs the BLAS settings below
if(NOT RP_PATH)
  find_program(RAMPART_EXECUTABLE rampart)
  if(NOT RAMPART_EXECUTABLE)
    message(FATAL_ERROR "rampart not found in PATH (or pass -DRP_PATH=<rampart install prefix or build-win directory>)")
  endif()
  execute_process(
    COMMAND ${RAMPART_EXECUTABLE} -c "console.log(process.installPath)"
    RESULT_VARIABLE _res OUTPUT_VARIABLE RP_PATH ERROR_VARIABLE _err
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _res EQUAL 0)
    message(FATAL_ERROR "rampart get installPath failed: ${_err}")
  endif()
endif()
file(TO_CMAKE_PATH "${RP_PATH}" RP_PATH)

function(lt_win_find OUTVAR WHAT)
  set(found "")
  foreach(cand ${ARGN})
    if(EXISTS "${cand}")
      get_filename_component(found "${cand}" ABSOLUTE)
      break()
    endif()
  endforeach()
  if(NOT found)
    list(JOIN ARGN "\n  " _c)
    message(FATAL_ERROR "rampart-langtools: ${WHAT} not found; looked for:\n  ${_c}")
  endif()
  set(${OUTVAR} "${found}" PARENT_SCOPE)
endfunction()

lt_win_find(_rp_h "rampart.h"
  "${RP_PATH}/include/rampart.h"
  "${RP_PATH}/../src/include/rampart.h")
get_filename_component(RP_INCLUDE_DIR "${_rp_h}" DIRECTORY)

lt_win_find(_rp_compat_h "rampart's compat layer (rp_compat.h)"
  "${RP_PATH}/include/compat/rp_compat.h"
  "${RP_PATH}/../src/compat/win/include/rp_compat.h")
get_filename_component(RP_COMPAT_INC "${_rp_compat_h}" DIRECTORY)

lt_win_find(RP_IMPLIB "rampart's import library (librampart.dll.a)"
  "${RP_PATH}/librampart.dll.a"
  "${RP_PATH}/lib/librampart.dll.a"
  "${RP_PATH}/bin/librampart.dll.a")

# rp_compat_cxx.h: the compat layer for C++ (faiss's file I/O); optional
set(RP_COMPAT_CXX "")
foreach(cand "${RP_COMPAT_INC}/rp_compat_cxx.h" "${RP_PATH}/../cmake/windows/rp_compat_cxx.h")
  if(EXISTS "${cand}")
    get_filename_component(RP_COMPAT_CXX "${cand}" ABSOLUTE)
    break()
  endif()
endforeach()

message(STATUS "rampart-langtools (Windows): headers ${RP_INCLUDE_DIR}, compat ${RP_COMPAT_INC}, "
               "import library ${RP_IMPLIB}")

# ---- BLAS/LAPACK for faiss: OpenBLAS, as rampart-sql uses ------------------
include(${CMAKE_CURRENT_LIST_DIR}/windows/openblas.cmake)

# lt_win_module(<target>): what a module DLL needs on Windows
function(lt_win_module target)
  target_include_directories(${target} BEFORE PRIVATE ${RP_INCLUDE_DIR} ${RP_COMPAT_INC})
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:C>:SHELL:-include \"${RP_COMPAT_INC}/rp_compat.h\">")
  # the C++ sources (clip_shim.cpp, faiss_detect.cpp) reach the compat layer
  # through <dlfcn.h> and the like: give them its C++ form, which takes the
  # C++ library headers first and leaves the I/O names (read, write, open,
  # close, ...) alone -- std::ifstream::read is called, not POSIX read()
  if(RP_COMPAT_CXX)
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include \"${RP_COMPAT_CXX}\">"
      "$<$<COMPILE_LANGUAGE:CXX>:-DRP_CXX_MMAP_ONLY>")
  endif()
  target_link_libraries(${target} PRIVATE ${RP_IMPLIB} pthread)
  # export everything, as the .so builds do: rampart-sql and the sibling
  # modules find the rp_* C APIs with dlsym(RTLD_DEFAULT, ...)
  target_link_options(${target} PRIVATE -Wl,--export-all-symbols)
  # The toolchain runtime (libc++, libunwind) is linked in: nothing of it is
  # shipped as a DLL.  winpthreads is the exception in the other direction:
  # rampart.exe exports its copy and RP_IMPLIB, first on the link line, is
  # where the pthread functions resolve, so the process has one thread table.
  target_link_options(${target} PRIVATE -static)
endfunction()
