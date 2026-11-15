cmake_minimum_required(VERSION 3.18)
project(ar5_basicmove LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(trajectory_preview cpp/trajectory_preview.cpp)
target_compile_options(trajectory_preview PRIVATE -Wall -Wextra -Wpedantic)
enable_testing()
add_executable(motion_test tests/motion_test.cpp)
target_include_directories(motion_test PRIVATE cpp)
target_compile_options(motion_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME motion_bounds COMMAND motion_test)
add_test(NAME preview_rejects_nan COMMAND trajectory_preview --delta-rad nan)
set_tests_properties(preview_rejects_nan PROPERTIES WILL_FAIL TRUE)

find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME pd_torque_semantics
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pd_torque.py")
  add_test(NAME pd_torque_preview
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/preview_pd_torque.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/examples/pd_torque.json")
endif()

option(BASICMOVE_WITH_SDK "Build the hardware example; requires the vendor SDK" OFF)
if(BASICMOVE_WITH_SDK)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "This example's SDK linking has only been checked on Linux.")
  endif()
  set(XCORE_SDK_ROOT "" CACHE PATH "SDK root containing include/rokae and lib/Linux")
  set(BASICMOVE_ROBOT_CLASS "" CACHE STRING "Explicit SDK class: xMateErProRobot or ArRobot")
  if(NOT BASICMOVE_ROBOT_CLASS MATCHES "^(xMateErProRobot|ArRobot)$")
    message(FATAL_ERROR "Select BASICMOVE_ROBOT_CLASS explicitly after checking your SDK/firmware. See README.md.")
  endif()
  # Re-resolve SDK artifacts when ROOT changes; never mix cached headers/libraries.
  unset(XCORE_SDK_INCLUDE CACHE)
  unset(XCORE_SDK_LIBRARY CACHE)
  unset(XCORE_MODEL_LIBRARY CACHE)
  find_path(XCORE_SDK_INCLUDE rokae/robot.h PATHS "${XCORE_SDK_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
  find_path(XCORE_EIGEN_INCLUDE Eigen/Core
    PATHS "${XCORE_SDK_ROOT}/external" "${XCORE_SDK_ROOT}/external/eigen3"
    PATH_SUFFIXES eigen3 eigen)
  if(NOT XCORE_EIGEN_INCLUDE)
    message(FATAL_ERROR "Eigen headers are required. Set XCORE_EIGEN_INCLUDE to the directory containing Eigen/Core.")
  endif()
  find_file(XCORE_SDK_LIBRARY libxCoreSDK.a
    PATHS "${XCORE_SDK_ROOT}/lib/Linux/${CMAKE_SYSTEM_PROCESSOR}" NO_DEFAULT_PATH REQUIRED)
  find_file(XCORE_MODEL_LIBRARY libxMateModel.a
    PATHS "${XCORE_SDK_ROOT}/lib/Linux/${CMAKE_SYSTEM_PROCESSOR}" NO_DEFAULT_PATH)
  find_package(Threads REQUIRED)
  add_executable(ar5_basicmove cpp/ar5_basicmove.cpp)
  target_compile_options(ar5_basicmove PRIVATE -Wall -Wextra -Wpedantic)
  target_include_directories(ar5_basicmove SYSTEM PRIVATE "${XCORE_SDK_INCLUDE}" "${XCORE_EIGEN_INCLUDE}")
  target_compile_definitions(ar5_basicmove PRIVATE EIGEN_DONT_ALIGN_STATICALLY
    BASICMOVE_ROBOT_CLASS=${BASICMOVE_ROBOT_CLASS})
  target_link_libraries(ar5_basicmove PRIVATE "${XCORE_SDK_LIBRARY}")
  if(XCORE_MODEL_LIBRARY)
    target_link_libraries(ar5_basicmove PRIVATE "${XCORE_MODEL_LIBRARY}")
  endif()
  target_link_libraries(ar5_basicmove PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  add_test(NAME sdk_help COMMAND ar5_basicmove --help)
  add_test(NAME sdk_rejects_unidentified_execution COMMAND ar5_basicmove movej
    --robot-ip 203.0.113.10 --joint 7 --delta-rad 0.01 --execute)
  add_test(NAME sdk_rejects_wrong_axis COMMAND ar5_basicmove movej
    --robot-ip 203.0.113.10 --joint 8 --delta-rad 0.01)
  set_tests_properties(sdk_rejects_unidentified_execution sdk_rejects_wrong_axis
    PROPERTIES WILL_FAIL TRUE TIMEOUT 5)
endif()
