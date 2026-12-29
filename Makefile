CXX ?= g++
mscrd/batch.so: mscrd/batch.cpp
	$(CXX) -std=c++17 -O3 -shared -fPIC $< -o $@
.PHONY: test
test: mscrd/batch.so
	python -m unittest discover -s tests -v
