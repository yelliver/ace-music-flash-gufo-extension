# ACE Music V1 Flash: a looped language model over music tokens, a
# flow-matching DiT and a spectral decoder, description and lyrics to audio.

gufo_extension_target(
  NAME gufo_ace_music_flash
  SOURCES
    checkpoint.cpp
    config.cpp
    decoder.cpp
    extension.cpp
    language_model.cpp
    protocol.cpp
    renderer.cpp
    request.cpp
    sampler.cpp
    song.cpp
    tokenizer.cpp
    tower.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo::qwen_family
)

if(TARGET gufo_ace_music_flash)
  target_include_directories(gufo_ace_music_flash PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
endif()

gufo_extension_target(
  NAME gufo_ace_music_flash_hip
  SOURCES
    hip/hip_ops.cpp
    hip/planned_gemm.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_ace_music_flash
    gufo_ext_runtime
    hip::host
    roc::hipblas
    roc::hipblaslt
)

if(TARGET gufo_ace_music_flash_hip)
  gufo_extension_hip_sources(gufo_ace_music_flash_hip
    SOURCES
      hip/kernels.hip
  )
  target_compile_definitions(gufo_ace_music_flash_hip PUBLIC ENGINE_ENABLE_HIP=1)
endif()

# gufo_ext_runtime only declares the public services; the test executables
# link the implementations themselves, the way the link contracts intend.
set(_ace_music_flash_test_libs
  gufo_ace_music_flash gufo_ext_runtime gufo_ext_core gufo::qwen_family)

# Needs no model files.
gufo_extension_target(
  NAME ace_music_flash_cpu_test
  SOURCES
    tests/cpu_test.cpp
  LINK_LIBRARIES
    ${_ace_music_flash_test_libs}
)
if(TARGET ace_music_flash_cpu_test)
  add_test(NAME ace_music_flash.cpu COMMAND ace_music_flash_cpu_test
    "${GUFO_EXTENSION_BUILD_ROOT}/reference/protocol_cases.json")
  set_tests_properties(ace_music_flash.cpu PROPERTIES
    LABELS "ace_music_flash;cpu")
endif()

# Needs a GPU and no model files.
gufo_extension_target(
  NAME ace_music_flash_hip_ops_test
  SOURCES
    tests/cpu_ops.cpp
    tests/hip_ops_test.cpp
  LINK_LIBRARIES
    gufo_ace_music_flash_hip
    ${_ace_music_flash_test_libs}
    gufo_ext_hip
    hip::host
)
if(TARGET ace_music_flash_hip_ops_test)
  target_compile_definitions(ace_music_flash_hip_ops_test PRIVATE
    ACE_MUSIC_FLASH_TEST_HIP)
  add_test(NAME ace_music_flash.hip_ops COMMAND ace_music_flash_hip_ops_test)
  set_tests_properties(ace_music_flash.hip_ops PROPERTIES
    LABELS "ace_music_flash;hip;gfx1151"
    RUN_SERIAL TRUE)
endif()

# Needs the weights and the records of reference/run_official.py.
gufo_extension_target(
  NAME ace_music_flash_oracle_test
  SOURCES
    tests/oracle_test.cpp
  LINK_LIBRARIES
    gufo_ace_music_flash_hip
    ${_ace_music_flash_test_libs}
    gufo_ext_hip
    hip::host
)
if(TARGET ace_music_flash_oracle_test)
  target_compile_definitions(ace_music_flash_oracle_test PRIVATE
    ACE_MUSIC_FLASH_TEST_HIP)
  # The same graphs with the rounding songs are made with.
  add_test(NAME ace_music_flash.oracle.official
    COMMAND ace_music_flash_oracle_test dit decoder official)
  set_tests_properties(ace_music_flash.oracle.official PROPERTIES
    LABELS "ace_music_flash;hip;gfx1151;external-model;slow"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE)
  foreach(stage decoder lm dit)
    add_test(NAME ace_music_flash.oracle.${stage}
      COMMAND ace_music_flash_oracle_test ${stage})
    set_tests_properties(ace_music_flash.oracle.${stage} PROPERTIES
      LABELS "ace_music_flash;hip;gfx1151;external-model;slow"
      SKIP_RETURN_CODE 77
      RUN_SERIAL TRUE)
  endforeach()
endif()

# A tool to run by hand, no test: times the candidates of planned_gemm.cpp.
gufo_extension_target(
  NAME ace_music_flash_gemm_bench
  SOURCES
    tests/gemm_bench.cpp
  LINK_LIBRARIES
    gufo_ace_music_flash_hip
    ${_ace_music_flash_test_libs}
    gufo_ext_hip
    hip::host
)

# Windows: the HIP runtime DLLs are staged next to gufo.exe in the build root,
# while the tests may live elsewhere. Without them on PATH, or with a mix of
# two sets, a test hangs or dies before it prints anything.
if(WIN32)
  foreach(_ace_music_flash_gpu_test IN ITEMS hip_ops oracle.decoder oracle.lm
                                             oracle.dit oracle.official)
    if(TEST ace_music_flash.${_ace_music_flash_gpu_test})
      set_tests_properties(ace_music_flash.${_ace_music_flash_gpu_test}
        PROPERTIES ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:${CMAKE_BINARY_DIR}")
    endif()
  endforeach()
endif()

# Source extensions own installation of their additional data and notices.
install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  DESTINATION share/licenses/gufo/extensions/ace_music_flash)
