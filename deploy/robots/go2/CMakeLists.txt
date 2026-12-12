cmake_minimum_required(VERSION 3.12)
project(go2_controller)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Where unitree_sdk2 (+ its cyclonedds) is installed. On the Go2 Jetson, /usr/local holds
# Unitree's old SDK/cyclonedds, so install the new SDK to its own prefix and point here.
set(UNITREE_SDK2_PREFIX "/usr/local" CACHE PATH "unitree_sdk2 install prefix")
set(CMAKE_BUILD_RPATH "${UNITREE_SDK2_PREFIX}/lib")

find_package(Boost REQUIRED COMPONENTS program_options)
find_package(yaml-cpp REQUIRED)

find_package(realsense2 QUIET)
if(realsense2_FOUND)
  message(STATUS "librealsense2 ${realsense2_VERSION} found: RealSense camera enabled")
  add_compile_definitions(USE_REALSENSE)
  link_libraries(realsense2::realsense2)
else()
  message(STATUS "librealsense2 not found: RealSense camera disabled")
endif()

if(CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    set(ONNXRUNTIME_DIR "${PROJECT_SOURCE_DIR}/../../thirdparty/onnxruntime-linux-x64-1.22.0")
elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    set(ONNXRUNTIME_DIR "${PROJECT_SOURCE_DIR}/../../thirdparty/onnxruntime-linux-aarch64-1.22.0")
endif()

include_directories(BEFORE
  ${UNITREE_SDK2_PREFIX}/include
  ${UNITREE_SDK2_PREFIX}/include/ddscxx
  ${UNITREE_SDK2_PREFIX}/include/iceoryx/v2.0.2
)
link_directories(BEFORE ${UNITREE_SDK2_PREFIX}/lib)

include_directories(
  /usr/include/eigen3
  include
  ${ONNXRUNTIME_DIR}/include
  ${PROJECT_SOURCE_DIR}/../../include/
)

link_libraries(
  unitree_sdk2 ddsc ddscxx rt pthread
  libboost_program_options.a libyaml-cpp.a fmt
  ${ONNXRUNTIME_DIR}/lib/libonnxruntime.so.1.22.0
)

file(GLOB_RECURSE ADD_SRC_LIST
  ${PROJECT_SOURCE_DIR}/src/*.cpp
)

add_library(${PROJECT_NAME}_lib ${ADD_SRC_LIST})
link_libraries(${PROJECT_NAME}_lib)

add_executable(go2_ctrl main.cpp)