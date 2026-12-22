CC = gcc
CFLAGS = -Wall -Wextra -O2 -Iinclude
SRCS = src/main.c src/arena.c src/quant.c src/layers.c
TARGET = edge_ai_engine

all:
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET) -lm

clean:
	rm -f $(TARGET)
