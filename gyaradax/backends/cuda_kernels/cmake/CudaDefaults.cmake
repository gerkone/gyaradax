if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(GPU_ARCHITECTURES "native" CACHE STRING
    "Target GPU compute capabilities (semicolon-separated, or 'native')")
