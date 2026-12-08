cmake_minimum_required(VERSION 3.16)

project(gids_native_tools LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(gids_storage_backend STATIC gids_storage_backend.cc)
target_include_directories(gids_storage_backend
  PUBLIC "${CMAKE_CURRENT_LIST_DIR}")

add_executable(gids_storage_backend_smoke gids_storage_backend_smoke.cc)
target_link_libraries(gids_storage_backend_smoke PRIVATE gids_storage_backend)

add_executable(gids_bam_artifact_calibration
  gids_bam_artifact_calibration.cc)
target_link_libraries(gids_bam_artifact_calibration
  PRIVATE gids_storage_backend)

add_library(gids_queue_model STATIC gids_queue_model.cc)
target_include_directories(gids_queue_model
  PUBLIC "${CMAKE_CURRENT_LIST_DIR}")

add_executable(gids_queue_model_smoke gids_queue_model_smoke.cc)
target_link_libraries(gids_queue_model_smoke PRIVATE gids_queue_model)

add_library(gids_page_cache STATIC gids_page_cache.cc)
target_include_directories(gids_page_cache
  PUBLIC "${CMAKE_CURRENT_LIST_DIR}")
target_link_libraries(gids_page_cache PUBLIC gids_storage_backend gids_queue_model)

add_executable(gids_storage_array_microbench
  gids_storage_array_microbench.cc)
target_link_libraries(gids_storage_array_microbench PRIVATE gids_page_cache)

add_executable(gids_stage1_microbench gids_stage1_microbench.cc)
target_link_libraries(gids_stage1_microbench PRIVATE gids_page_cache)

add_library(gids_ssd_model STATIC
  ../../gpu-simulator/gpgpu-sim/src/gpgpu-sim/gids_ssd_model.cc)
target_include_directories(gids_ssd_model PUBLIC
  "${CMAKE_CURRENT_LIST_DIR}/../../gpu-simulator/gpgpu-sim/src/gpgpu-sim")

add_executable(gids_ssd_model_smoke gids_ssd_model_smoke.cc)
target_link_libraries(gids_ssd_model_smoke PRIVATE gids_ssd_model)

enable_testing()
add_test(NAME gids_ssd_model_smoke COMMAND gids_ssd_model_smoke)
