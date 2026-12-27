find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(PC_OPUS QUIET opus)
endif()

find_path(OPUS_INCLUDE_DIR opus/opus.h
    HINTS ${PC_OPUS_INCLUDEDIR} ${PC_OPUS_INCLUDE_DIRS} ${OPUS_ROOT})
find_library(OPUS_LIBRARY NAMES opus opus_static libopus libopus_static
    HINTS ${PC_OPUS_LIBDIR} ${PC_OPUS_LIBRARY_DIRS} ${OPUS_ROOT})

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Opus REQUIRED_VARS OPUS_LIBRARY OPUS_INCLUDE_DIR
    VERSION_VAR PC_OPUS_VERSION)

if(Opus_FOUND AND NOT TARGET Opus::opus)
    add_library(Opus::opus UNKNOWN IMPORTED)
    set_target_properties(Opus::opus PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${OPUS_INCLUDE_DIR}"
        IMPORTED_LOCATION "${OPUS_LIBRARY}")
endif()

mark_as_advanced(OPUS_INCLUDE_DIR OPUS_LIBRARY)
