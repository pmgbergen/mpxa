# Recursively find all .cpp and .h files in the tests directory
file(GLOB_RECURSE TEST_FILES CONFIGURE_DEPENDS "*.cpp" "*.h")

# Add the test executable
add_executable(${TEST_EXECUTABLE} ${TEST_FILES})

# Link the test executable with Google Test and the library
target_link_libraries(${TEST_EXECUTABLE} PRIVATE ${GTEST_LIBRARIES}  ${LIBRARY_NAME})

# Discover and register individual Google Test cases with CTest
gtest_discover_tests(${TEST_EXECUTABLE})

# Directory of the committed reference data, independent of the build directory.
target_compile_definitions(${TEST_EXECUTABLE} PRIVATE
    MPXA_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/cpp/data")
