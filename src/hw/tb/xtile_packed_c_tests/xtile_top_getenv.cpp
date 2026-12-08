// ram1p1rwbe declares this DPI function under VERILATOR.
// No RAM preload is enabled in this test.
#include <cstdlib>
extern "C" const char* getenvval(const char* env_name) {
    const char* value = std::getenv(env_name);
    return value ? value : "";
}
