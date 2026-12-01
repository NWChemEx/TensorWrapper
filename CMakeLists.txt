# Copyright 2026 NWChemEx-Project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.14)

# Downloads common CMake modules used throughout NWChemEx. Included before
# project() so nwx_set_version() is available to compute the version.
include(cmake/get_nwx_cmake.cmake)

# Version from scikit-build-core (wheels/sdists) or the latest git tag.
include(nwx_set_version)
nwx_set_version(tw_version "${CMAKE_CURRENT_LIST_DIR}")
project(tensorwrapper VERSION "${tw_version}" LANGUAGES CXX)

include(disable_in_source_builds)
include(set_default_nwx_options)
option(ENABLE_CUTENSOR         "Enable cuTENSOR GPU backend"           OFF)

# Documentation target
include(nwx_cxx_api_docs)
nwx_cxx_api_docs("cxx/include" "cxx/src")

# Dependencies
set(TENSORWRAPPER_DEPENDENCIES utilities parallelzone wtf eigen boost)
if(ENABLE_SIGMA)
    list(APPEND TENSORWRAPPER_DEPENDENCIES sigma)
endif()
include(get_dependencies)
get_dependencies(${TENSORWRAPPER_DEPENDENCIES})

# TODO: ENABLE_CUTENSOR handling

# Build the library
include(nwx_library)
nwx_library(${PROJECT_NAME} "cxx/include" "cxx/src"
    utilities parallelzone wtf
    PUBLIC eigen boost)

# ENABLE_SIGMA is declared as an option() by set_default_nwx_options, but that
# alone doesn't reach the preprocessor -- floating_point.hpp's #ifdef
# ENABLE_SIGMA needs the compile definition too.
target_compile_definitions(${PROJECT_NAME} PUBLIC
    $<$<BOOL:${ENABLE_SIGMA}>:ENABLE_SIGMA>)

# How sigma is linked depends on where it came from (see
# NWXCMake/cmake/dependencies/sigma.cmake).
#
# From the qcuncertainty-sigma wheel it is the IMPORTED target nwx::sigma, and
# it is linked like any other public dependency. It has to be: ENABLE_SIGMA is
# a PUBLIC definition, so anything built against the installed tensorwrapper
# package compiles the sigma code paths in our headers and needs sigma's
# headers too. The generated tensorwrapperConfig.cmake then finds sigma (from
# the same wheel) before including our targets.
#
# Built from source, it is the raw "sigma" target CMaize defines, which is not
# IMPORTED and isn't part of this project's own install(EXPORT) set. Requiring
# it there fails at generate time ("target tensorwrapper... requires target
# sigma that is not in any export set"), so it is linked BUILD_INTERFACE-only.
# That keeps it available to this build (this target's own sources, and other
# in-build consumers like the test binaries and Python module), but the
# installed package is then only usable by consumers who provide sigma's
# headers themselves.
if(ENABLE_SIGMA)
    if("${NWX_DEP_TARGET_sigma}" STREQUAL "nwx::sigma")
        target_link_libraries(${PROJECT_NAME} PUBLIC nwx::sigma)
    elseif("${SKBUILD_STATE}" STREQUAL "wheel")
        # A wheel whose config can not provide sigma breaks every package
        # built against it, so don't produce one.
        message(FATAL_ERROR
            "ENABLE_SIGMA is on, but sigma was not resolved from the "
            "qcuncertainty-sigma wheel, which this wheel build requires.")
    else()
        target_link_libraries(${PROJECT_NAME} PUBLIC
            $<BUILD_INTERFACE:${NWX_DEP_TARGET_sigma}>)
    endif()
endif()

# Generated config headers (e.g. from configure_file) live in binary dir
target_include_directories(${PROJECT_NAME} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>)

# Python module
include(nwx_python_module)
nwx_python_module(${PROJECT_NAME} "cxx/src")

# C++ tests
include(catch2_tests_from_dir)
catch2_tests_from_dir(
    "unit_test_${PROJECT_NAME}"
    "tests/cxx/unit_tests/${PROJECT_NAME}"
    ${PROJECT_NAME}
    PRIVATE_INCLUDES cxx/src
)
catch2_tests_from_dir(
    "test_acceptance_${PROJECT_NAME}"
    "tests/cxx/acceptance_tests/${PROJECT_NAME}"
    ${PROJECT_NAME}
    PRIVATE_INCLUDES cxx/src
)
catch2_tests_from_dir(
    "test_performance_${PROJECT_NAME}"
    "tests/cxx/performance_tests/${PROJECT_NAME}"
    ${PROJECT_NAME}
    PRIVATE_INCLUDES cxx/src
)

# py_test_tensorwrapper: a pybind11 module exposing C++ test fixtures to
# tests/python/unit_tests/*.py (e.g. tensor/test_tensor.py imports
# py_test_tensorwrapper.testing). Not part of the installed package --
# test-only, built in place alongside the other test binaries.
if(BUILD_PYBIND11_BINDINGS AND BUILD_TESTING)
    nwx_python_module(py_test_tensorwrapper "tests/python/unit_tests" NO_INSTALL)
endif()
