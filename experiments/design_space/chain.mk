# Run from tests/sw/full. Keep the production backend definitions unchanged.
MODE := profile
PROFILE_CASES := 1
REPORT := signature
XTILE_DMA_CACHE_SYNC := 0
BUILD_DIR := $(abspath ../../../build/design_space/chain/$(VARIANT))
ifeq ($(VARIANT),B0)
BACKEND := scalar
else ifeq ($(VARIANT),B1)
BACKEND := scalar
override BACKEND_SOURCES_scalar := src/projection4.c src/backends/scalar/requantization.c
else ifeq ($(VARIANT),X1)
# Keep both attention products on XTile, but use the scalar conversions.
BACKEND := xtile-xreqr
override BACKEND_SOURCES_xtile-xreqr := src/projection.c src/backends/scalar/requantization.c
else ifeq ($(VARIANT),X2)
BACKEND := xtile-xreqr
else
$(error Unknown VARIANT)
endif
include Makefile.xreqr
$(BUILD_DIR)/src/projection4.o: $(PROJECT_DIR)/experiments/design_space/projection4.c
	mkdir -p "$(@D)"
	$(RISCV_PREFIX)gcc $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"
