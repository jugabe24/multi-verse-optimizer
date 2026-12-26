cmake_minimum_required(VERSION 3.10)
project(mvo C CXX)

# Folder with the CEC2017 benchmark: https://github.com/dmolina/cec2017real
set(CEC2017_DIR "${CMAKE_SOURCE_DIR}/cec2017real/code" CACHE PATH "CEC2017 benchmark sources")

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(cec17 STATIC "${CEC2017_DIR}/cec17.c" "${CEC2017_DIR}/cec17_test_func.c")
target_include_directories(cec17 PUBLIC "${CEC2017_DIR}")
target_link_libraries(cec17 m)

foreach(algorithm mvo mvo_memetic mvo_restart)
  add_executable(${algorithm} ${algorithm}.cc)
  target_link_libraries(${algorithm} cec17)
endforeach()
