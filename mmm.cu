#include <iostream>
#include <vector>
#include <random>

// CUDA kernel for matrix multiplication
__global__ void matrix_multiply_kernel(const float* a, const float* b, float* c, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += a[row * n + i] * b[i * n + col];
        }
        c[row * n + col] = sum;
    }
}

// Function to initialize a matrix with random values
void initialize_matrix(float* matrix, int n) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(0.0, 1.0);
    for (int i = 0; i < n * n; ++i) {
        matrix[i] = dis(gen);
    }
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <matrix_dimension>" << std::endl;
        return 1;
    }

    int n = std::stoi(argv[1]);

    size_t matrix_size = n * n * sizeof(float);

    // Host-side matrices
    std::vector<float> h_a(n * n);
    std::vector<float> h_b(n * n);
    std::vector<float> h_c(n * n);

    initialize_matrix(h_a.data(), n);
    initialize_matrix(h_b.data(), n);

    // Device-side pointers
    float* d_a;
    float* d_b;
    float* d_c;

    // Allocate memory on the device
    cudaMalloc(&d_a, matrix_size);
    cudaMalloc(&d_b, matrix_size);
    cudaMalloc(&d_c, matrix_size);

    // Copy data from host to device
    cudaMemcpy(d_a, h_a.data(), matrix_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), matrix_size, cudaMemcpyHostToDevice);

    // Define grid and block dimensions
    int block_size = 16;
    dim3 dim_grid((n + block_size - 1) / block_size, (n + block_size - 1) / block_size);
    dim3 dim_block(block_size, block_size);

    // Launch the CUDA kernel
    matrix_multiply_kernel<<<dim_grid, dim_block>>>(d_a, d_b, d_c, n);

    // Copy result from device to host
    cudaMemcpy(h_c.data(), d_c, matrix_size, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
}
