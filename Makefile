# Zebra Strikes Back Makefile (GPL v2)
CC      ?= gcc
CFLAGS_COMMON = -std=c11 -Wall -Wextra -Wno-unused-function -pthread -D_GNU_SOURCE
LDFLAGS = -lm -pthread

SRCS = src/bitboard.c src/tt.c src/eval.c src/search.c src/main.c
DEPS = src/platform.h src/bitboard.h src/tt.h src/eval.h src/mpc.h src/search.h

.PHONY: all clean test portable

all: zebra-sb zebra-sb-train

zebra-sb: $(SRCS) $(DEPS)
	$(CC) $(CFLAGS_COMMON) -O3 -march=x86-64-v3 -flto -DNDEBUG $(SRCS) -o zebra-sb $(LDFLAGS)

zebra-sb-portable: $(SRCS) $(DEPS)
	$(CC) $(CFLAGS_COMMON) -O3 -DNDEBUG $(SRCS) -o zebra-sb-portable $(LDFLAGS)

zebra-sb-train: src/bitboard.c src/eval.c src/trainer.c src/platform.h src/bitboard.h src/eval.h
	$(CC) $(CFLAGS_COMMON) -O3 -march=x86-64-v3 -flto -DNDEBUG src/bitboard.c src/eval.c src/trainer.c -o zebra-sb-train $(LDFLAGS)

test: zebra-sb
	./zebra-sb --test

wasm: $(SRCS) $(DEPS)
	emcc $(CFLAGS_COMMON) -O3 -msimd128 -DNDEBUG $(SRCS) -o zebra-sb.html

clean:
	rm -f zebra-sb zebra-sb-portable zebra-sb-train zebra-sb.html zebra-sb.js zebra-sb.wasm
