# Builds the parts that need no GPU on a machine gufo itself does not support,
# such as a Mac, against the headers and sources of a gufo checkout:
#
#   cmake -S dev -B build/dev -G Ninja -DGUFO_SOURCE_DIR=<gufo checkout>
#   cmake --build build/dev && ctest --test-dir build/dev
#
# The product build is extension.cmake, inside gufo.
cmake_minimum_required(VERSION 3.27)
project(ace_music_flash_dev LANGUAGES CXX)
set(GUFO_SOURCE_DIR "" CACHE PATH "gufo checkout")
if(NOT EXISTS "${GUFO_SOURCE_DIR}/include/gufo/ext/registry.hpp")
  message(FATAL_ERROR "set GUFO_SOURCE_DIR to a gufo checkout")
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
enable_testing()
find_package(Threads REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc)
find_program(CARGO cargo REQUIRED)

# gufo reads JSON, safetensors and tokenizer.json in Rust.
configure_file(rust/Cargo.toml.in rust/Cargo.toml @ONLY)
file(WRITE "${CMAKE_BINARY_DIR}/rust/src/lib.rs"
  "pub use gufo_gguf; pub use gufo_json; pub use gufo_safetensors; pub use gufo_tokenizer_json;\n")
set(rust_library "${CMAKE_BINARY_DIR}/rust/target/release/libgufo_host_dev.a")
add_custom_command(OUTPUT "${rust_library}"
  COMMAND "${CARGO}" build --release --quiet
  WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/rust"
  DEPENDS "${CMAKE_BINARY_DIR}/rust/Cargo.toml")
add_custom_target(rust_formats DEPENDS "${rust_library}")

file(GLOB format_includes "${GUFO_SOURCE_DIR}/src/formats/*/include")
add_library(gufo_host STATIC
  "${GUFO_SOURCE_DIR}/src/formats/gguf/cpp/gguf_reader.cpp"
  "${GUFO_SOURCE_DIR}/src/formats/json/cpp/json.cpp"
  "${GUFO_SOURCE_DIR}/src/formats/safetensors/cpp/safetensors.cpp"
  "${GUFO_SOURCE_DIR}/src/families/qwen/text/tokenizer.cpp"
  "${GUFO_SOURCE_DIR}/src/platform/os/mapped_file.cpp")
add_dependencies(gufo_host rust_formats)
if(APPLE)
  set_source_files_properties("${GUFO_SOURCE_DIR}/src/platform/os/mapped_file.cpp"
    PROPERTIES COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/darwin_compat.hpp")
endif()
target_include_directories(gufo_host PUBLIC
  "${GUFO_SOURCE_DIR}" "${GUFO_SOURCE_DIR}/include" ${format_includes})
target_link_libraries(gufo_host PUBLIC "${rust_library}" ICU::uc Threads::Threads)

set(root "${CMAKE_CURRENT_SOURCE_DIR}/..")
add_library(model STATIC
  ${root}/checkpoint.cpp
  ${root}/config.cpp
  ${root}/decoder.cpp
  ${root}/language_model.cpp
  ${root}/protocol.cpp
  ${root}/renderer.cpp
  ${root}/request.cpp
  ${root}/sampler.cpp
  ${root}/song.cpp
  ${root}/tokenizer.cpp
  ${root}/tower.cpp
  ${root}/tests/cpu_ops.cpp)
target_include_directories(model PUBLIC ${root})
target_link_libraries(model PUBLIC gufo_host)
target_compile_options(model PRIVATE -Wall -Wextra -Wconversion -Wno-sign-conversion)
if(APPLE)
  target_compile_definitions(model PRIVATE ACE_MUSIC_FLASH_ACCELERATE ACCELERATE_NEW_LAPACK)
  target_link_libraries(model PUBLIC "-framework Accelerate")
endif()

add_executable(cpu_test ${root}/tests/cpu_test.cpp)
target_link_libraries(cpu_test PRIVATE model)
add_test(NAME cpu COMMAND cpu_test ${root}/reference/protocol_cases.json)

# The HIP operators on the CPU: their kernels run through hip_emulation/.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(kernels "${CMAKE_BINARY_DIR}/kernels_emulated.cpp")
add_custom_command(OUTPUT "${kernels}"
  COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/hip_emulation/translate.py
    ${root}/hip/kernels.hip "${kernels}"
  DEPENDS ${root}/hip/kernels.hip hip_emulation/translate.py)
add_executable(ops_test
  ${root}/tests/hip_ops_test.cpp
  ${root}/hip/hip_ops.cpp
  ${root}/hip/planned_gemm.cpp
  "${kernels}"
  hip_emulation/emulation.cpp)
target_include_directories(ops_test PRIVATE hip_emulation)
target_compile_definitions(ops_test PRIVATE ACE_MUSIC_FLASH_TEST_HIP ACE_MUSIC_FLASH_EMULATED)
target_compile_options(ops_test PRIVATE -Wno-deprecated-declarations)
target_link_libraries(ops_test PRIVATE model)
add_test(NAME ops COMMAND ops_test)

# Loads whole models in FP32, so neither the default build nor ctest has it.
add_executable(oracle_test EXCLUDE_FROM_ALL ${root}/tests/oracle_test.cpp)
target_link_libraries(oracle_test PRIVATE model)
