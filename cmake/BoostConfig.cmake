# The vendored Boost header-only libraries (git submodules in extern/).
# This is a package so that CMake can list Boost in the SBOM.

set(_boost_libs
    assert
    config
    core
    histogram
    mp11
    throw_exception
    variant2)

foreach(_boost_lib IN LISTS _boost_libs)
  if(NOT TARGET Boost::${_boost_lib})
    add_library(Boost::${_boost_lib} INTERFACE IMPORTED)
    set_target_properties(
      Boost::${_boost_lib}
      PROPERTIES INTERFACE_INCLUDE_DIRECTORIES
                 "${CMAKE_CURRENT_LIST_DIR}/../extern/${_boost_lib}/include" SPDX_LICENSE
                                                                             "BSL-1.0")
  endif()
endforeach()

unset(_boost_lib)
unset(_boost_libs)
