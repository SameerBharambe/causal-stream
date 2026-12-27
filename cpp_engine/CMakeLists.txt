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

add_executable(test_ring test_ring.cpp)
target_link_libraries(test_ring PRIVATE causal_ring_c Threads::Threads)

enable_testing()
add_test(NAME cpp20_ring_tests COMMAND test_ring)

set(CS_CPP_TARGETS bench_ring causal_ring_c test_ring)

if(ENABLE_SANITIZERS AND NOT MSVC)
    set_tests_properties(cpp20_ring_tests PROPERTIES ENVIRONMENT "ASAN_OPTIONS=detect_leaks=0")
    foreach(target IN LISTS CS_CPP_TARGETS)
        target_compile_options(${target} PRIVATE -O1 -g -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endforeach()
else()
    foreach(target IN LISTS CS_CPP_TARGETS)
        target_compile_options(${target} PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -Wall -Wextra -Wpedantic>
            $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4>
        )
    endforeach()
endif()
