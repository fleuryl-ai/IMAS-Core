project( lowlevel-tests )

# Add the metadata extractor test
add_subdirectory(metadata_extractor)

# FlexBuffers serializer backend: reading <buffer> of an unused builder must
# be a clean refusal, not a segfault.
add_executable(test_flexbuffers_empty_buffer test_flexbuffers_empty_buffer.cpp)
target_link_libraries(test_flexbuffers_empty_buffer PRIVATE al)
add_test(NAME test_flexbuffers_empty_buffer COMMAND test_flexbuffers_empty_buffer)
