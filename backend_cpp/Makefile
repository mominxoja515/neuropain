CC       := gcc
CXX      := g++
NVCC     := $(shell command -v nvcc 2>/dev/null)
BUILD    := build
TARGET   := $(BUILD)/neuropain_engine
TEST_BIN := $(BUILD)/neuropain_unit_tests

PKG_CFLAGS := $(shell pkg-config --cflags sqlite3 libturbojpeg libpng fftw3f libcurl openssl zlib)
PKG_LIBS   := $(shell pkg-config --libs sqlite3 libturbojpeg libpng fftw3f libcurl openssl zlib)
GTEST_LIBS := $(shell pkg-config --libs gtest_main 2>/dev/null || echo "-lgtest_main -lgtest")

CFLAGS   := -std=c11 -O3 -march=native -fopenmp -Wall -Wextra -Icore -Iinclude $(PKG_CFLAGS)
CXXFLAGS := -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter -Icore -Iinclude $(PKG_CFLAGS)
LDFLAGS  := -fopenmp $(PKG_LIBS) -lrt -lpthread -ldl -lm

HEADERS  := $(wildcard include/*.hpp core/*.h)
C_SRCS   := core/neuropain_core.c
LIB_CXX_SRCS := \
	src/image_codec.cpp \
	src/ort_runtime.cpp \
	src/camera_node.cpp \
	src/vision_c_core_node.cpp \
	src/depth_ai_node.cpp \
	src/biometrics_telemetry_node.cpp \
	src/history_db_node.cpp \
	src/web_bridge_node.cpp

MAIN_OBJ     := $(BUILD)/src/main.o
C_OBJS       := $(patsubst %.c,$(BUILD)/%.o,$(C_SRCS))
LIB_CXX_OBJS := $(patsubst %.cpp,$(BUILD)/%.o,$(LIB_CXX_SRCS))
TEST_OBJS    := $(BUILD)/tests/test_phase1_p0.o

ifneq ($(NVCC),)
  CUDA_OBJ := $(BUILD)/core/neuropain_cuda.o
  CXXFLAGS += -DNEUROPAIN_HAS_CUDA=1
  LDFLAGS  += -L/opt/cuda/lib64 -L/usr/local/cuda/lib64 -lcudart
else
  CUDA_OBJ :=
endif

.PHONY: all test clean

all: $(TARGET)

$(TARGET): $(C_OBJS) $(LIB_CXX_OBJS) $(MAIN_OBJ) $(CUDA_OBJ)
	@mkdir -p $(dir $@)
	$(CXX) $^ -o $@ $(LDFLAGS)
	@echo "[OK] Built native C++20 engine -> $@"

$(TEST_BIN): $(C_OBJS) $(LIB_CXX_OBJS) $(TEST_OBJS) $(CUDA_OBJ)
	@mkdir -p $(dir $@)
	$(CXX) $^ -o $@ $(LDFLAGS) $(GTEST_LIBS)
	@echo "[OK] Built C++20 GoogleTest suite -> $@"

test: $(TEST_BIN)
	./$(TEST_BIN)

$(BUILD)/%.o: %.c $(HEADERS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

ifneq ($(NVCC),)
$(BUILD)/core/neuropain_cuda.o: core/neuropain_cuda.cu $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -gencode arch=compute_50,code=sm_50 -gencode arch=compute_61,code=sm_61 --compiler-options '-fPIC -fopenmp' -Icore -c $< -o $@
endif

clean:
	rm -rf $(BUILD)
