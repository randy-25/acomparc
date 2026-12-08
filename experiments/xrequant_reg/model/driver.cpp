#include "xrequant_model.hpp"
#include <iostream>
#include <string>

int main() {
    xreqr::Machine machine;
    std::string command;
    while (std::cin >> command) {
        if (command == "RESET") {
            machine.reset(); std::cout << "OK\n";
        } else if (command == "WRITE") {
            unsigned reg; uint64_t value;
            if (!(std::cin >> std::dec >> reg >> std::hex >> value) || reg > 31) return 2;
            machine.write(reg, value); std::cout << "OK\n";
        } else if (command == "READ") {
            unsigned reg;
            if (!(std::cin >> std::dec >> reg) || reg > 31) return 2;
            std::cout << "VALUE " << std::hex << machine.read(reg) << '\n';
        } else if (command == "STEP") {
            uint32_t instruction;
            if (!(std::cin >> std::hex >> instruction)) return 2;
            try {
                machine.step(instruction); std::cout << "OK\n";
            } catch (const xreqr::Fault& fault) {
                std::cout << "TRAP " << std::dec << fault.cause << ' '
                          << std::hex << fault.instruction << '\n';
            }
        } else return 2;
    }
    return 0;
}
