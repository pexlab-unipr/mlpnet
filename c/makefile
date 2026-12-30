# Name of the executable
TARGET ?= main_peaks

# Directory where DeTecTUM is located
DETECTUM_DIR ?= ../../detectum

# Additional compiler flags (e.g. EXTRA_CFLAGS="-O3 -fopt-info-vec=vec.log")
EXTRA_CFLAGS ?=

CC = gcc
CFLAGS = -std=c99 -Wall -Wextra -Wpedantic $(EXTRA_CFLAGS) -D DTM_MATF_PRINT_DISABLE
LFLAGS = -lm

SRC = $(DETECTUM_DIR)/src/detectum.c src/mlpnet.c demo/$(TARGET).c
INC = -I inc -I $(DETECTUM_DIR)/inc -I $(DETECTUM_DIR)/demo/utils

.PHONY: all

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(INC) $(SRC) $(LFLAGS) -o $@
