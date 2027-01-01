cmake_minimum_required(VERSION 3.24)
project(cuda_infer LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_executable(cuda_infer src/infer.cu)
target_link_libraries(cuda_infer PRIVATE CUDA::cudart)

set(LLAMA_DIR /home/ubuntu/WorkSpace/X/AI-Side/llama.cpp)
add_executable(llama_ref src/llama_ref.cpp)
target_include_directories(llama_ref PRIVATE
    ${LLAMA_DIR}/include
    ${LLAMA_DIR}/ggml/include
)
target_link_directories(llama_ref PRIVATE ${LLAMA_DIR}/build/bin)
target_link_libraries(llama_ref PRIVATE llama ggml ggml-base ggml-cpu)
set_target_properties(llama_ref PROPERTIES
    BUILD_RPATH ${LLAMA_DIR}/build/bin
    INSTALL_RPATH ${LLAMA_DIR}/build/bin
)
