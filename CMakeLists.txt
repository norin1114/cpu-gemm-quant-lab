cmake_minimum_required(VERSION 3.20)
project(cpu_gemm_quant_lab VERSION 0.1.0 LANGUAGES CXX)

#ライブラリ本体
add_library(gemm_lab
    src/sgemm.cpp
    src/quant_gemv.cpp
)
target_include_directories(gemm_lab PUBLIC include)
target_compile_features(gemm_lab PUBLIC cxx_std_20)
target_compile_options(gemm_lab PRIVATE
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion
)

# OpenMPの有効化（マルチスレッド並列化用）
find_package(OpenMP REQUIRED)
target_link_libraries(gemm_lab PRIVATE OpenMP::OpenMP_CXX)

include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(googletest)

#単体テスト
enable_testing()
add_executable(test_sgemm tests/test_sgemm.cpp)
target_link_libraries(test_sgemm PRIVATE gemm_lab GTest::gtest_main)
target_compile_options(test_sgemm PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)

include(GoogleTest)
gtest_discover_tests(test_sgemm)

add_executable(test_quant_gemv tests/test_quant_gemv.cpp)
target_link_libraries(test_quant_gemv PRIVATE gemm_lab GTest::gtest_main)
target_compile_options(test_quant_gemv PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
gtest_discover_tests(test_quant_gemv)

# ベンチマーク（BUILD_BENCHMARKS=ON のときのみビルド）
if(BUILD_BENCHMARKS)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        googlebenchmark
        URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(googlebenchmark)

    add_executable(bench_gemm benchmarks/bench_gemm.cpp)
    target_link_libraries(bench_gemm PRIVATE gemm_lab benchmark::benchmark)
    target_compile_options(bench_gemm PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
endif()