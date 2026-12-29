CXX      := clang++
METAL    := xcrun metal
METALLIB := xcrun metallib

CXXFLAGS  := -std=c++20 -O2 -Wall -Wextra -Ishaders -Isrc
OBJCFLAGS := -std=c++20 -O2 -Wall -Wextra -fobjc-arc -Ishaders -Isrc
LDFLAGS   := -framework Metal -framework Foundation
MFLAGS    := -std=metal3.1 -O2 -Wall

BUILD    := build
TARGET   := $(BUILD)/metal-tscc
LIB      := $(BUILD)/ts_shaders.metallib

SHADER_HDRS := shaders/ts_common.h shaders/ts_arm64_enc.h

.PHONY: all clean verify test-daemon bench

all: $(LIB) $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/ts_scan.air: shaders/ts_scan.metal shaders/ts_common.h | $(BUILD)
	$(METAL) $(MFLAGS) -c shaders/ts_scan.metal -o $@

$(BUILD)/ts_tables.air: shaders/ts_tables.metal shaders/ts_common.h | $(BUILD)
	$(METAL) $(MFLAGS) -c shaders/ts_tables.metal -o $@

$(BUILD)/ts_lex_codegen.air: shaders/ts_lex_codegen.metal $(SHADER_HDRS) | $(BUILD)
	$(METAL) $(MFLAGS) -c shaders/ts_lex_codegen.metal -o $@

$(LIB): $(BUILD)/ts_scan.air $(BUILD)/ts_tables.air $(BUILD)/ts_lex_codegen.air
	$(METALLIB) $^ -o $@

$(BUILD)/embedded_metallib.cpp: $(LIB) src/embedded_metallib.hpp | $(BUILD)
	python3 -c 'import sys; d=open(sys.argv[1],"rb").read(); f=open(sys.argv[2],"w"); f.write("#include \"embedded_metallib.hpp\"\nnamespace tscc {\nextern const uint8_t kEmbeddedMetallib[] = {\n"); [f.write(",".join(str(b) for b in d[i:i+24])+",\n") for i in range(0,len(d),24)]; f.write("};\nextern const size_t kEmbeddedMetallibSize = %d;\n} // namespace tscc\n" % len(d))' $< $@

$(BUILD)/embedded_metallib.o: $(BUILD)/embedded_metallib.cpp src/embedded_metallib.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/io_util.o: src/io_util.cpp src/io_util.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c src/io_util.cpp -o $@

$(BUILD)/char_set_eval.o: src/char_set_eval.cpp src/char_set_eval.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c src/char_set_eval.cpp -o $@

$(BUILD)/meta_parse.o: src/meta_parse.cpp src/meta_parse.hpp src/char_set_eval.hpp shaders/ts_common.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c src/meta_parse.cpp -o $@

$(BUILD)/macho.o: src/macho.cpp src/macho.hpp src/io_util.hpp shaders/ts_common.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c src/macho.cpp -o $@

$(BUILD)/gpu_pipeline.o: src/gpu_pipeline.mm src/gpu_pipeline.hpp src/embedded_metallib.hpp src/io_util.hpp src/meta_parse.hpp src/macho.hpp $(SHADER_HDRS) | $(BUILD)
	$(CXX) $(OBJCFLAGS) -c src/gpu_pipeline.mm -o $@

$(BUILD)/daemon.o: src/daemon.cpp src/daemon.hpp src/gpu_pipeline.hpp src/io_util.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c src/daemon.cpp -o $@

$(BUILD)/main.o: src/main.cpp src/daemon.hpp src/gpu_pipeline.hpp shaders/ts_common.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c src/main.cpp -o $@

$(TARGET): $(BUILD)/embedded_metallib.o $(BUILD)/io_util.o $(BUILD)/char_set_eval.o $(BUILD)/meta_parse.o $(BUILD)/macho.o $(BUILD)/gpu_pipeline.o $(BUILD)/daemon.o $(BUILD)/main.o
	$(CXX) $^ $(LDFLAGS) -o $@

verify: all
	python3 tests/verify_all_25.py

test-daemon: all
	python3 tests/test_daemon.py

bench: all
	python3 bench_25.py

clean:
	rm -rf $(BUILD)
