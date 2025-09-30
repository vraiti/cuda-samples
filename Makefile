all:
	nvcc mmm.cu -o mmm_cuda
	g++ mmm.cpp -o mmm_cpu
