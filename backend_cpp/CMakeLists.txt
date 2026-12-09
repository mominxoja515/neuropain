cmake_minimum_required(VERSION 3.18)
project(neuropain_engine LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)
find_package(OpenMP REQUIRED)
find_package(PkgConfig REQUIRED)

pkg_check_modules(SQLITE3 REQUIRED sqlite3)
pkg_check_modules(TURBOJPEG REQUIRED libturbojpeg)
pkg_check_modules(PNG REQUIRED libpng)
pkg_check_modules(FFTW3F REQUIRED fftw3f)
pkg_check_modules(CURL REQUIRED libcurl)
pkg_check_modules(OPENSSL REQUIRED openssl)
pkg_check_modules(ZLIB REQUIRED zlib)

# Optional OpenCV C++ support (auto-detected if installed on Arch Linux)
find_package(OpenCV QUIET)
# Optional CUDA C GPU Kernels (Maxwell sm_50 + Pascal sm_61 dual-arch fatbin for MX130)
include(CheckLanguage)
check_language(CUDA)

set(CORE_SOURCES
  core/neuropain_core.c
)

set(ENGINE_LIB_SOURCES
  src/image_codec.cpp
  src/ort_runtime.cpp
  src/camera_node.cpp
  src/vision_c_core_node.cpp
  src/depth_ai_node.cpp
  src/biometrics_telemetry_node.cpp
  src/history_db_node.cpp
  src/web_bridge_node.cpp
)

add_library(neuropain_engine_lib STATIC ${CORE_SOURCES} ${ENGINE_LIB_SOURCES})

target_include_directories(neuropain_engine_lib PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${SQLITE3_INCLUDE_DIRS}
  ${TURBOJPEG_INCLUDE_DIRS}
  ${PNG_INCLUDE_DIRS}
  ${FFTW3F_INCLUDE_DIRS}
  ${CURL_INCLUDE_DIRS}
  ${OPENSSL_INCLUDE_DIRS}
  ${ZLIB_INCLUDE_DIRS}
)

target_compile_options(neuropain_engine_lib PRIVATE
  $<$<COMPILE_LANGUAGE:C>:-O3 -march=native -Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra -Wno-unused-parameter>
)

target_link_libraries(neuropain_engine_lib PUBLIC
  Threads::Threads
  OpenMP::OpenMP_C
  OpenMP::OpenMP_CXX
  ${SQLITE3_LIBRARIES}
  ${TURBOJPEG_LIBRARIES}
  ${PNG_LIBRARIES}
  ${FFTW3F_LIBRARIES}
  ${CURL_LIBRARIES}
  ${OPENSSL_LIBRARIES}
  ${ZLIB_LIBRARIES}
  rt
  dl
  m
)

if(OpenCV_FOUND)
  message(STATUS "[NeuroPain] OpenCV ${OpenCV_VERSION} detected — enabling OpenCV acceleration")
  target_compile_definitions(neuropain_engine_lib PUBLIC NEUROPAIN_HAS_OPENCV=1)
  target_include_directories(neuropain_engine_lib PUBLIC ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(neuropain_engine_lib PUBLIC ${OpenCV_LIBS})
endif()

if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_ARCHITECTURES 50 61)
  message(STATUS "[NeuroPain] CUDA nvcc detected — compiling MX130 kernels (sm_50 + sm_61)")
  add_library(neuropain_cuda_obj OBJECT core/neuropain_cuda.cu)
  target_include_directories(neuropain_cuda_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/core)
  target_compile_options(neuropain_cuda_obj PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
  target_sources(neuropain_engine_lib PRIVATE $<TARGET_OBJECTS:neuropain_cuda_obj>)
  target_compile_definitions(neuropain_engine_lib PUBLIC NEUROPAIN_HAS_CUDA=1)
  target_link_libraries(neuropain_engine_lib PUBLIC cudart)
else()
  message(STATUS "[NeuroPain] nvcc not found — using AVX2/OpenMP C++20 fallbacks")
endif()

add_executable(neuropain_engine src/main.cpp)
target_link_libraries(neuropain_engine PRIVATE neuropain_engine_lib)

# Native C++20 Unit Tests (GoogleTest -> `ctest --output-on-failure` / `make test`)
enable_testing()
find_package(GTest QUIET)
if(GTest_FOUND)
  message(STATUS "[NeuroPain] GoogleTest detected — building C++ unit test suite")
  add_executable(neuropain_unit_tests tests/test_phase1_p0.cpp)
  target_link_libraries(neuropain_unit_tests PRIVATE neuropain_engine_lib GTest::gtest_main)
  add_test(NAME phase1_p0_tests COMMAND neuropain_unit_tests)
endif()
