# filter_def.cmake -- write a module-definition (.def) file exporting the
# symbols that a set of object files define and whose names match KEEP.
#
#   cmake -DLIST=<file listing objects> -DOUT=<x.def> -DKEEP=<regex> -P filter_def.cmake
#
# What CMake's WINDOWS_EXPORT_ALL_SYMBOLS does (cmake -E __create_def), but
# filtered: "everything" from MSVC objects includes the C runtime's inline
# helpers compiled into each one (__local_stdio_printf_options and the like),
# and a module linking the DLL would then bind some of its OWN C runtime calls
# to those exports -- through the delay-load stub, before the DLL is loaded.

execute_process(COMMAND ${CMAKE_COMMAND} -E __create_def ${OUT}.all ${LIST}
                RESULT_VARIABLE _rc)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "filter_def: cmake -E __create_def failed")
endif()
file(STRINGS ${OUT}.all _lines)
set(_def "EXPORTS\n")
set(_n 0)
foreach(_l IN LISTS _lines)
  string(STRIP "${_l}" _s)
  if(_s STREQUAL "EXPORTS" OR _s STREQUAL "")
    continue()
  endif()
  string(REGEX REPLACE "[ \t].*$" "" _name "${_s}")     # drop a trailing DATA
  if(_name MATCHES "${KEEP}")
    string(APPEND _def "    ${_s}\n")
    math(EXPR _n "${_n} + 1")
  endif()
endforeach()
file(WRITE ${OUT} "${_def}")
message(STATUS "filter_def: ${_n} exports -> ${OUT}")
