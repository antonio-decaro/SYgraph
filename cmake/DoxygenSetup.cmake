# Copyright (c) 2025 University of Salerno
# SPDX-License-Identifier: Apache-2.0

option(SYGRAPH_DOCS "Generate documentation" OFF)

function(sygraph_resolve_doxygen out_executable)
  find_package(Doxygen QUIET)
  if (DOXYGEN_FOUND)
    set(${out_executable} "${DOXYGEN_EXECUTABLE}" PARENT_SCOPE)
    return()
  endif()

  if (NOT CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    message(FATAL_ERROR
      "Doxygen was not found and automatic bootstrap is only supported on Linux x86_64 hosts. "
      "Install Doxygen manually or configure with -DSYGRAPH_DOCS=OFF.")
  endif()

  set(_doxygen_version "1.16.1")
  set(_archive_name "doxygen-${_doxygen_version}.linux.bin.tar.gz")
  # GitHub release assets are immutable and served from a CDN; doxygen.nl is kept as a fallback.
  # Both mirrors serve the same file, verified against the pinned hash below.
  string(REPLACE "." "_" _release_tag "Release_${_doxygen_version}")
  set(_archive_urls
      "https://github.com/doxygen/doxygen/releases/download/${_release_tag}/${_archive_name}"
      "https://www.doxygen.nl/files/${_archive_name}")
  set(_archive_sha256 "a56f885d37e3aae08a99f638d17bbb381224c03a878d9e2dda4f9fa4baf1d8bd")
  set(_tools_dir "${CMAKE_BINARY_DIR}/tools")
  set(_archive_path "${_tools_dir}/${_archive_name}")
  set(_extract_dir "${_tools_dir}/doxygen-${_doxygen_version}")

  file(MAKE_DIRECTORY "${_tools_dir}")

  if (NOT EXISTS "${_archive_path}")
    message(STATUS "Doxygen not found. Downloading pinned Doxygen ${_doxygen_version} binary.")
    set(_download_errors "")
    foreach(_archive_url IN LISTS _archive_urls)
      file(
        DOWNLOAD
        "${_archive_url}"
        "${_archive_path}"
        EXPECTED_HASH "SHA256=${_archive_sha256}"
        STATUS _download_status
        TLS_VERIFY ON
      )
      list(GET _download_status 0 _download_code)
      list(GET _download_status 1 _download_message)
      if (_download_code EQUAL 0)
        break()
      endif()
      # Drop a partial or mismatching file so the next mirror (or the next configure) starts clean.
      file(REMOVE "${_archive_path}")
      message(STATUS "Doxygen download from ${_archive_url} failed: ${_download_message}")
      string(APPEND _download_errors "\n  ${_archive_url}: ${_download_message}")
    endforeach()
    if (NOT EXISTS "${_archive_path}")
      message(FATAL_ERROR
        "Failed to download Doxygen ${_doxygen_version}:${_download_errors}\n"
        "Install Doxygen manually or configure with -DSYGRAPH_DOCS=OFF.")
    endif()
  endif()

  # The release archive wraps everything in a doxygen-<version>/ folder.
  set(_downloaded_doxygen "${_extract_dir}/doxygen-${_doxygen_version}/bin/doxygen")
  if (NOT EXISTS "${_downloaded_doxygen}")
    file(MAKE_DIRECTORY "${_extract_dir}")
    file(ARCHIVE_EXTRACT INPUT "${_archive_path}" DESTINATION "${_extract_dir}")
  endif()

  if (NOT EXISTS "${_downloaded_doxygen}")
    message(FATAL_ERROR
      "Downloaded Doxygen archive did not contain the expected executable at ${_downloaded_doxygen}. "
      "Install Doxygen manually or configure with -DSYGRAPH_DOCS=OFF.")
  endif()

  set(${out_executable} "${_downloaded_doxygen}" PARENT_SCOPE)
endfunction()

# Add documentation target
if (SYGRAPH_DOCS)
  sygraph_resolve_doxygen(SYGRAPH_DOXYGEN_EXECUTABLE)
  # Set the output directory for the documentation
  set(DOXYGEN_OUTPUT_DIR ${CMAKE_BINARY_DIR}/docs)
  
  # Update the Doxyfile with project-specific information
  set(DOXYGEN_IN ${CMAKE_SOURCE_DIR}/docs/Doxyfile)
  set(DOXYGEN_OUT ${CMAKE_BINARY_DIR}/Doxyfile)
  
  # The main page, the user guide pages (docs/pages/*.md) and the API reference generated from the headers.
  set(DOXYGEN_INPUT_FILES "${CMAKE_SOURCE_DIR}/docs/index.md ${CMAKE_SOURCE_DIR}/docs/pages/ ${CMAKE_SOURCE_DIR}/include/")
  # Absolute path: Doxygen runs from the build directory, where a bare "index.md" is not found.
  set(DOXYGEN_MAINPAGE "${CMAKE_SOURCE_DIR}/docs/index.md")
  # Light-background logo by default; tweaks.css swaps in the dark-background one in dark mode.
  set(DOXYGEN_LOGO_PATH "${CMAKE_SOURCE_DIR}/docs/images/sygraph-logo-light.png")
  set(DOXYGEN_LOGO_DARK_PATH "${CMAKE_SOURCE_DIR}/docs/images/sygraph-logo-dark.png")

  # Diagrams inlined in the pages with \htmlinclude, so they follow the light and dark themes.
  set(DOXYGEN_EXAMPLE_PATH "${CMAKE_SOURCE_DIR}/docs/images")

  # doxygen-awesome-css theme (sidebar-only variant with dark mode toggle).
  set(_awesome_dir "${CMAKE_SOURCE_DIR}/docs/doxygen-awesome")
  set(DOXYGEN_EXTRA_STYLE
      "${_awesome_dir}/doxygen-awesome.css \
${_awesome_dir}/doxygen-awesome-sidebar-only.css \
${_awesome_dir}/doxygen-awesome-sidebar-only-darkmode-toggle.css \
${CMAKE_SOURCE_DIR}/docs/tweaks.css")
  set(_awesome_scripts
      doxygen-awesome-darkmode-toggle.js
      doxygen-awesome-fragment-copy-button.js
      doxygen-awesome-interactive-toc.js
      doxygen-awesome-paragraph-link.js)
  # The Performance page's interactive charts (loaded by docs/pages/performance.md).
  set(DOXYGEN_EXTRA_FILES "${DOXYGEN_LOGO_DARK_PATH} \
${CMAKE_SOURCE_DIR}/docs/performance/perf-charts.js \
${CMAKE_SOURCE_DIR}/docs/performance/perf-charts.css \
${CMAKE_SOURCE_DIR}/docs/performance/perf-data.js ")
  set(_awesome_script_tags "")
  foreach(_script IN LISTS _awesome_scripts)
    string(APPEND DOXYGEN_EXTRA_FILES "${_awesome_dir}/${_script} ")
    string(APPEND _awesome_script_tags
           "<script type=\"text/javascript\" src=\"$relpath^${_script}\"></script>\n")
  endforeach()
  # "View on GitHub" button in the sidebar title area (styled in tweaks.css). No semicolons: this is a CMake string.
  string(APPEND _awesome_script_tags
         "<script type=\"text/javascript\">\n"
         "  document.addEventListener('DOMContentLoaded', function() {\n"
         "    var title = document.getElementById('titlearea')\n"
         "    if (!title) return\n"
         "    var link = document.createElement('a')\n"
         "    link.id = 'github-link'\n"
         "    link.href = 'https://github.com/antonio-decaro/SYgraph'\n"
         "    link.target = '_blank'\n"
         "    link.rel = 'noopener'\n"
         "    link.textContent = 'View on GitHub'\n"
         "    title.appendChild(link)\n"
         "  })\n"
         "</script>\n")
  string(APPEND _awesome_script_tags
         "<script type=\"text/javascript\">\n"
         "  DoxygenAwesomeDarkModeToggle.init()\n"
         "  DoxygenAwesomeFragmentCopyButton.init()\n"
         "  DoxygenAwesomeInteractiveToc.init()\n"
         "  DoxygenAwesomeParagraphLink.init()\n"
         "</script>\n")

  # The theme's scripts must be loaded from the HTML header. Start from the default header of the
  # Doxygen actually in use, so the template always matches its version, and inject the scripts.
  set(_default_header_dir "${CMAKE_BINARY_DIR}/doxygen-header")
  file(MAKE_DIRECTORY "${_default_header_dir}")
  execute_process(
    COMMAND "${SYGRAPH_DOXYGEN_EXECUTABLE}" -w html header.html footer.html style.css
    WORKING_DIRECTORY "${_default_header_dir}"
    RESULT_VARIABLE _header_result
    OUTPUT_QUIET ERROR_QUIET)
  if (NOT _header_result EQUAL 0 OR NOT EXISTS "${_default_header_dir}/header.html")
    message(FATAL_ERROR "Failed to generate the default Doxygen HTML header with ${SYGRAPH_DOXYGEN_EXECUTABLE}.")
  endif()
  file(READ "${_default_header_dir}/header.html" _header)
  string(REPLACE "</head>" "${_awesome_script_tags}</head>" _header "${_header}")
  set(DOXYGEN_HTML_HEADER "${CMAKE_BINARY_DIR}/doxygen-header.html")
  file(WRITE "${DOXYGEN_HTML_HEADER}" "${_header}")

  configure_file(${DOXYGEN_IN} ${DOXYGEN_OUT} @ONLY)

  # Configure a target for generating the documentation
  add_custom_target(doc
    COMMAND ${SYGRAPH_DOXYGEN_EXECUTABLE} ${DOXYGEN_OUT}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Generating API documentation with Doxygen"
    VERBATIM
  )
  add_dependencies(sygraph doc)

  install(DIRECTORY ${DOXYGEN_OUTPUT_DIR}
          DESTINATION share/doc/SYgraph)
endif()
