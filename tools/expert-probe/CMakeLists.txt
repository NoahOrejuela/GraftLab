add_executable(llama-probe probe.cpp)
target_link_libraries(llama-probe PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(llama-probe PRIVATE cxx_std_17)
