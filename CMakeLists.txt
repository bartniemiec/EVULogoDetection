cmake_minimum_required(VERSION 3.10)
project(WykrywanieSymboli)

# Wymagany standard C++
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Szukanie biblioteki OpenCV w systemie
find_package(OpenCV REQUIRED)

# Dołączenie nagłówków OpenCV
include_directories(${OpenCV_INCLUDE_DIRS})

# Stworzenie pliku wykonywalnego z naszego kodu
add_executable(WykrywanieSymboli main.cpp)

# Podpięcie bibliotek OpenCV do naszego programu
target_link_libraries(WykrywanieSymboli ${OpenCV_LIBS})

target_compile_definitions(WykrywanieSymboli PRIVATE "PROJECT_PATH=\"${CMAKE_SOURCE_DIR}\"")