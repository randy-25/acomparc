// Required by ram1p1rwbe's Verilator DPI declaration, even with PRELOAD=0
// in simulator versions that retain the otherwise unused DPI wrapper.
#include <cstdlib>

extern "C" const char* getenvval(const char* env_name) {
    const char* value = std::getenv(env_name);
    return value ? value : "";
}
