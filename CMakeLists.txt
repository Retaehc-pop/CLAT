cmake_minimum_required(VERSION 3.25)

project(clat VERSION 1.0 LANGUAGES CXX)


# c++ standard
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ======== MPI ========
find_package(MPI REQUIRED)


# ======== CLI11 ========
include(FetchContent)
FetchContent_Declare(
    cli11
    GIT_REPOSITORY https://github.com/CLIUtils/CLI11
    GIT_TAG v2.6.1  
)
FetchContent_MakeAvailable(cli11)


# ======== JSON ========
FetchContent_Declare(
    json
    GIT_REPOSITORY https://github.com/nlohmann/json
    GIT_TAG v3.12.0
)
FetchContent_MakeAvailable(json)


add_executable(clat src/main.cpp)
target_compile_options(clat PUBLIC -O3 -march=native)
target_include_directories(clat PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(clat PRIVATE MPI::MPI_CXX CLI11::CLI11 nlohmann_json::nlohmann_json)
set_target_properties(clat PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

message(STATUS "MPI FOUND : ${MPI_CXX_FOUND}")
message(STATUS "MPI Compiler : ${MPI_CXX_COMPILER}")
