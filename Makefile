# Convenience wrapper around cargo for the evaluation aggregator.

CARGO ?= cargo
TARGET_DIR ?= target
export CARGO_TARGET_DIR = $(TARGET_DIR)

.PHONY: all build test bench clean

all: build

build:
	$(CARGO) build --release

# The full conformance + performance suite.
test:
	$(CARGO) test --release

# Throughput and memory figures (rerun a few times on a quiet machine).
bench:
	$(CARGO) test --release --test perf --test memory -- --nocapture

example:
	$(CARGO) run --release --example cards

clean:
	$(CARGO) clean
