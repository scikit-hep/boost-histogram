# Read the version of the vendored Boost libraries from Boost.Config

file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/../extern/config/include/boost/version.hpp" _boost_version
     REGEX "#define BOOST_VERSION [0-9]+")
string(REGEX MATCH "[0-9]+$" _boost_version "${_boost_version}")
math(EXPR _boost_major "${_boost_version} / 100000")
math(EXPR _boost_minor "${_boost_version} / 100 % 1000")
math(EXPR _boost_patch "${_boost_version} % 100")

set(PACKAGE_VERSION "${_boost_major}.${_boost_minor}.${_boost_patch}")
set(PACKAGE_VERSION_COMPATIBLE TRUE)

unset(_boost_version)
unset(_boost_major)
unset(_boost_minor)
unset(_boost_patch)
