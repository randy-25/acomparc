.DEFAULT_GOAL := riscv
.DELETE_ON_ERROR:
SHELL := /bin/bash
TEST_DIR := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
PROJECT_DIR := $(abspath $(TEST_DIR)/../../..)
EXPERIMENT_DIR := $(PROJECT_DIR)
SW_TESTS_DIR := $(PROJECT_DIR)/tests/sw
SW_DIR := $(PROJECT_DIR)/src/sw
BACKEND ?= custom
MODE ?= test
PROFILE_CASES ?= 1
ifneq ($(MODE),test)
ifneq ($(MODE),profile)
$(error MODE must be test or profile)
endif
endif
PROFILE_FLAG := $(if $(filter profile,$(MODE)),1,0)
REPORT ?= console
ifeq ($(REPORT),signature)
SIGNATURE_FLAG := 1
else ifeq ($(REPORT),console)
SIGNATURE_FLAG := 0
else
$(error REPORT must be console or signature)
endif
XREQR_FLAG := $(if $(filter xreqr xtile-xreqr,$(BACKEND)),1,0)
PARAMS_DIR ?= $(EXPERIMENT_DIR)/build/parameter_export/c
GOLDEN_DIR ?= $(EXPERIMENT_DIR)/build/fixtures/full
MODE_DIR := $(if $(filter profile,$(MODE)),profile$(PROFILE_CASES),test)
BUILD_DIR ?= $(EXPERIMENT_DIR)/build/tests/full/$(BACKEND)/$(MODE_DIR)$(if $(filter signature,$(REPORT)),/signature)
RISCV_PREFIX ?= riscv64-unknown-elf-
SPIKE ?= $(if $(and $(filter 1,$(XREQR_FLAG)),$(SPIKE_XREQR)),$(SPIKE_XREQR),spike)
ISA ?= rv64imc_zicsr$(if $(filter signature,$(REPORT)),_zifencei)
CVW_ROOT ?= $(HOME)/Documents/ACompArc/cvw
CVW_COMMON ?= $(CVW_ROOT)/examples/C/common
WALLYCONF ?= rv64gc
WSIM_FLAGS ?=
BENCHMARK_DIR := $(PROJECT_DIR)/experiments/xrequant_reg/benchmark
BLOCKS := 0 1 2 3 4 5 6 7
BACKEND_SOURCES_scalar := src/backends/scalar/projection.c src/backends/scalar/requantization.c
BACKEND_SOURCES_custom := src/projection.c src/requantization.c
BACKEND_SOURCES_xreqr := src/backends/scalar/projection.c src/backends/xreqr/requantization.c
BACKEND_SOURCES_xtile-xreqr := src/projection.c src/backends/xreqr/requantization.c
ifeq ($(BACKEND_SOURCES_$(BACKEND)),)
$(error BACKEND must be one of: scalar custom xreqr xtile-xreqr)
endif
LOCAL_SOURCES := src/model.c src/layernorm.c src/attention.c src/residual.c src/gelu.c \
    $(BACKEND_SOURCES_$(BACKEND)) tests/full/test_allblocks.c $(foreach b,$(BLOCKS),src/blocks/block$(b).c)
LOCAL_OBJECTS := $(addprefix $(BUILD_DIR)/,$(LOCAL_SOURCES:.c=.o))
PARAM_OBJECTS := $(foreach b,$(BLOCKS),$(BUILD_DIR)/params/block$(b)_params.o)
ifeq ($(REPORT),signature)
RUNTIME_OBJECTS := $(BUILD_DIR)/runtime/start_signature.o
LINK_SCRIPT := $(BENCHMARK_DIR)/link.ld
else
RUNTIME_OBJECTS := $(BUILD_DIR)/runtime/crt.o $(BUILD_DIR)/runtime/syscalls.o
LINK_SCRIPT := $(CVW_COMMON)/test.ld
endif
OBJECTS := $(LOCAL_OBJECTS) $(PARAM_OBJECTS) $(BUILD_DIR)/fixtures/full_golden.o $(RUNTIME_OBJECTS)
DEPS := $(OBJECTS:.o=.d)
CPPFLAGS += -I "$(SW_DIR)" -I "$(SW_DIR)/blocks" \
    -I "$(PARAMS_DIR)" -I "$(GOLDEN_DIR)" -DPROFILE_ONLY=$(PROFILE_FLAG) \
    -DPROFILE_CASE_COUNT=$(PROFILE_CASES) -DBUILD_BACKEND_NAME='"$(BACKEND)"' \
    -DBUILD_XREQR=$(XREQR_FLAG) -DBUILD_SIGNATURE=$(SIGNATURE_FLAG)
CFLAGS := -std=gnu11 -O2 -Wall -Wextra -march=$(ISA) -mabi=lp64 -mcmodel=medany \
    -fno-tree-loop-distribute-patterns
LDFLAGS := -march=$(ISA) -mabi=lp64 -mcmodel=medany -nostdlib -static -T "$(LINK_SCRIPT)"
ifeq ($(REPORT),signature)
CFLAGS += -msmall-data-limit=0 -ffreestanding
LDFLAGS += -Wl,--no-relax
endif
ELF := $(BUILD_DIR)/test_allblocks.elf
DISASM := $(BUILD_DIR)/test_allblocks.dis
SIGNATURE := $(abspath $(BUILD_DIR)/spike.signature)
TRACE := $(abspath $(BUILD_DIR)/wally_compact.trace)
WALLY_LOG := $(abspath $(BUILD_DIR)/wally.log)
.PHONY: all riscv run rtl disasm inspect clean
all: riscv
riscv: $(ELF)
$(BUILD_DIR)/src/%.o: $(SW_DIR)/%.c
	mkdir -p "$(@D)"
	$(RISCV_PREFIX)gcc $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"
$(BUILD_DIR)/tests/%.o: $(SW_TESTS_DIR)/%.c
	mkdir -p "$(@D)"
	$(RISCV_PREFIX)gcc $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"
$(BUILD_DIR)/params/%.o: $(PARAMS_DIR)/%.c
	mkdir -p "$(@D)"
	$(RISCV_PREFIX)gcc $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"
$(BUILD_DIR)/fixtures/%.o: $(GOLDEN_DIR)/%.c
	mkdir -p "$(@D)"
	$(RISCV_PREFIX)gcc $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"
$(BUILD_DIR)/runtime/crt.o: $(CVW_COMMON)/crt.S
	mkdir -p "$(@D)"
	$(RISCV_PREFIX)gcc $(CFLAGS) -I "$(CVW_COMMON)" -MMD -MP -c "$<" -o "$@"
$(BUILD_DIR)/runtime/syscalls.o: $(CVW_COMMON)/syscalls.c
	mkdir -p "$(@D)"
	$(RISCV_PREFIX)gcc $(CFLAGS) -I "$(CVW_COMMON)" -MMD -MP -c "$<" -o "$@"
$(BUILD_DIR)/runtime/start_signature.o: $(TEST_DIR)/start_signature.S
	mkdir -p "$(@D)"
	$(RISCV_PREFIX)gcc $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"
$(ELF): $(OBJECTS) $(LINK_SCRIPT)
	$(RISCV_PREFIX)gcc $(LDFLAGS) $(OBJECTS) -lgcc -o "$@"
ifeq ($(REPORT),signature)
run: $(ELF)
	rm -f "$(SIGNATURE)"
	"$(SPIKE)" --isa=$(ISA) "+signature=$(SIGNATURE)" +signature-granularity=8 "$<"
	python3 "$(TEST_DIR)/read_signature.py" spike "$(SIGNATURE)" "$(BACKEND)" $(if $(filter profile,$(MODE)),$(PROFILE_CASES),0)
rtl: $(ELF)
	rm -f "$(TRACE)"
	set -o pipefail && cd "$(CVW_ROOT)" && source ./setup.sh && cd sim && \
		wsim "$(WALLYCONF)" "$(abspath $<)" --sim verilator $(WSIM_FLAGS) \
		$(if $(filter profile,$(MODE)),--args "+XTILE_COMPACT_TRACE=$(TRACE)") | tee "$(WALLY_LOG)"
	grep -F -- "$(abspath $<) succeeded.  Brilliant!!!" "$(WALLY_LOG)"
ifeq ($(MODE),profile)
	python3 "$(TEST_DIR)/read_signature.py" wally "$(TRACE)" "$(BACKEND)" "$(PROFILE_CASES)"
endif
else
run: $(ELF)
	"$(SPIKE)" --isa=$(ISA) "$<"
rtl:
	$(MAKE) -C "$(TEST_DIR)" BACKEND="$(BACKEND)" MODE="$(MODE)" \
		PROFILE_CASES="$(PROFILE_CASES)" REPORT=signature rtl
endif
disasm: $(DISASM)
$(DISASM): $(ELF)
	$(RISCV_PREFIX)objdump -d "$<" > "$@"
inspect: $(ELF)
	$(RISCV_PREFIX)readelf -A "$<"
	$(RISCV_PREFIX)size "$<"
clean:
	rm -f $(OBJECTS) $(DEPS) "$(ELF)" "$(DISASM)"
-include $(DEPS)
