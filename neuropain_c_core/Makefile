# NeuroPain AI Hybrid CUDA C (sm_61 / sm_50) + OpenMP CPU C Acceleration Core
CC          := gcc
NVCC        := $(shell command -v nvcc 2>/dev/null || (test -x /opt/cuda/bin/nvcc && echo /opt/cuda/bin/nvcc) || (test -x /usr/local/cuda/bin/nvcc && echo /usr/local/cuda/bin/nvcc))
CUDA_ARCH   ?= sm_61

BUILD_DIR   := build
INC_DIR     := include
SRC_DIR     := src

CPU_LIB     := $(BUILD_DIR)/libneuropain_core.so
CUDA_LIB    := $(BUILD_DIR)/libneuropain_cuda.so

CFLAGS      := -O3 -fPIC -shared -fopenmp -march=native -Wall -Wextra -I$(INC_DIR)
LDFLAGS     := -lm -fopenmp

# Support both sm_61 (requested target) and sm_50 (MX130 Maxwell GM108) cleanly via fatbin when nvcc is present
NVCC_FLAGS  := -O3 -arch=$(CUDA_ARCH) -gencode arch=compute_50,code=sm_50 -gencode arch=compute_61,code=sm_61 --compiler-options '-fPIC -fopenmp' -shared -I$(INC_DIR)

.PHONY: all cpu cuda clean info

all: cpu cuda

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

cpu: $(BUILD_DIR) $(CPU_LIB)

$(CPU_LIB): $(SRC_DIR)/neuropain_core.c $(INC_DIR)/neuropain_core.h
	@echo "[CC] Building OpenMP CPU C core -> $@"
	$(CC) $(CFLAGS) $(SRC_DIR)/neuropain_core.c -o $@ $(LDFLAGS)

cuda: $(BUILD_DIR)
ifneq ($(strip $(NVCC)),)
	@echo "[NVCC] Building CUDA GPU kernels ($(CUDA_ARCH) + sm_50) -> $(CUDA_LIB)"
	$(NVCC) $(NVCC_FLAGS) $(SRC_DIR)/neuropain_cuda.cu -o $(CUDA_LIB)
else
	@echo "[NVCC] nvcc not found — skipping libneuropain_cuda.so (OpenMP CPU C fallbacks active in libneuropain_core.so)"
endif

info:
	@echo "CC        = $(CC)"
	@echo "NVCC      = $(if $(strip $(NVCC)),$(NVCC),not installed)"
	@echo "CUDA_ARCH = $(CUDA_ARCH)"
	@echo "CPU_LIB   = $(CPU_LIB)"
	@echo "CUDA_LIB  = $(CUDA_LIB)"

clean:
	rm -rf $(BUILD_DIR)
