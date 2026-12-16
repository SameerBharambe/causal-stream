cmake_minimum_required(VERSION 3.20)
project(causal_stream_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_SANITIZERS "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

find_package(Threads REQUIRED)

add_executable(bench_ring bench_ring.cpp)
target_link_libraries(bench_ring PRIVATE Threads::Threads)

add_library(causal_ring_c SHARED ring_c_api.cpp)
set_target_properties(causal_ring_c PROPERTIES OUTPUT_NAME "causal_ring_c")

if(ENABLE_SANITIZERS AND NOT MSVC)
    target_compile_options(bench_ring PRIVATE -O1 -g -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined)
    target_link_options(bench_ring PRIVATE -fsanitize=address,undefined)
    target_compile_options(causal_ring_c PRIVATE -O1 -g -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined)
    target_link_options(causal_ring_c PRIVATE -fsanitize=address,undefined)
else()
    target_compile_options(bench_ring PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -Wall -Wextra -Wpedantic>
        $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4>
    )
    target_compile_options(causal_ring_c PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -Wall -Wextra -Wpedantic>
        $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4>
    )
endif()
