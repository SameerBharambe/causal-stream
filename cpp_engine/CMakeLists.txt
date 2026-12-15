cmake_minimum_required(VERSION 3.20)
project(geo_causal_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(bench_ring bench_ring.cpp)
target_compile_options(bench_ring PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -march=native -Wall -Wextra -pthread>
    $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4>
)
