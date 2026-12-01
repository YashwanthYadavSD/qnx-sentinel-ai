CC      = qcc -Vgcc_ntox86_64
CXX     = qcc -Vgcc_ntox86_64_gpp -lang-c++
CFLAGS  = -Wall -Wextra -O2 -Iinclude
CXXFLAGS= -std=gnu++17 -D_QNX_SOURCE -Wall -Wextra -O2 -Iinclude
LDFLAGS = -lsocket

TARGET  = build/sentinel_qnx
OBJS    = build/qnx_ipc_core.o build/qnx_bridge.o

all: $(TARGET)

$(TARGET): $(OBJS)
	@mkdir -p $(@D)
	$(CXX) -o $@ $^ $(LDFLAGS)

build/qnx_ipc_core.o: src/qnx_ipc_core.c include/sentinel_ipc.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c -o $@ src/qnx_ipc_core.c

build/qnx_bridge.o: src/qnx_bridge.cpp include/sentinel_ipc.h
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c -o $@ src/qnx_bridge.cpp

clean:
	rm -f build/*.o $(TARGET)

.PHONY: all clean
