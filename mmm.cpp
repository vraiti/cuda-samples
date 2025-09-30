#include <iostream>
#include <vector>
#include <random>

// Function for CPU matrix multiplication
void cpu_matrix_multiply(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& c, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k) {
                sum += a[i * n + k] * b[k * n + j];
            }
            c[i * n + j] = sum;
        }
    }
}

// Function to initialize a matrix with random values
void initialize_matrix(std::vector<float>& matrix, int n) {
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
    
    // Host-side matrices
    std::vector<float> a(n * n);
    std::vector<float> b(n * n);
    std::vector<float> c(n * n);

    initialize_matrix(a, n);
    initialize_matrix(b, n);
    
    cpu_matrix_multiply(a, b, c, n);

    return 0;
}
