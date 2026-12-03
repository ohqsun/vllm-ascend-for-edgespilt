cmake_minimum_required(VERSION 3.16)
project(edge_cloud_cycle_stamp)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(RUN_MODE npu)
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
find_file(ASCENDC_CMAKE ascendc.cmake PATHS
    "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/ascendc_devkit/tikcpp/samples/cmake"
    REQUIRED NO_DEFAULT_PATH)
include(${ASCENDC_CMAKE})
set(STAMP_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../csrc/kernels/edge_cloud_cycle_stamp.cpp"
    CACHE FILEPATH "Cycle timestamp kernel")
ascendc_library(edge_cloud_cycle_stamp SHARED ${STAMP_SOURCE})
