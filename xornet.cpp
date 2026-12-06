#include <iostream>
#include <iomanip>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <vector>
#include <algorithm>
#include <x86intrin.h>
#include <immintrin.h>
#include <omp.h>
using namespace std;

const float data_in[8] = {0,0, 0,1, 1,0, 1,1};
const float data_out[4] = {0, 1, 1, 0};

const uint32_t input_size = 2;
const uint32_t hidden_size = 4;
const uint32_t output_size = 1;

float lr=5e-1;
uint32_t epochs = 10000;

int print_matrix(const float* mat,uint64_t x, uint64_t y) {
    if (x == 0 || y == 0 || mat == nullptr) {
        std::cout << "Ma tran rong hoac khong hop le!\n";
        return 1;
    }

    std::ios_base::fmtflags old_flags = std::cout.flags();
    std::streamsize old_prec = std::cout.precision();

    std::cout << std::fixed << std::setprecision(2);
    for (uint64_t i = 0; i < x; ++i) {
        for (uint64_t j = 0; j < y; ++j) {
            std::cout << std::setw(8) << mat[i * y + j] << " ";
        }
        std::cout << "\n";
    }

    std::cout.flags(old_flags);
    std::cout.precision(old_prec);
    return 0;

}

void transpose(const float* src, float* dst, size_t rows, size_t cols)
{
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < cols; ++j)
            dst[j * rows + i] = src[i * cols + j];
}

void matmul(const float* a,const float* b, float* c,
                uint64_t M, uint64_t N, uint64_t K){


    for(uint64_t idx=0;idx<M*N;++idx){c[idx]=0;}

    for(uint64_t i=0; i<M; ++i){
        for(uint64_t k=0;k<K;++k){
            float mul = a[i*K+k];
            for(uint64_t j=0;j<N;++j){c[i*N+j] += mul*b[k*N+j];}
            //for(uint64_t j=0;j<N;++j){c[i*N+j] = fmaf(mul, b[k*N+j], c[i*N+j]);}
        }
    }
}
void add_bias(const float* a, const float* bias, float* out, 
               uint64_t x,uint64_t y){
    for(uint64_t i=0;i<x;++i){
        for(uint64_t j=0;j<y;++j){out[i*y+j]=a[i*y+j]+bias[j];}
    }
}

void tanhf(float* x, float* out, uint32_t size){
	for(int i=0;i<size;++i){out[i] = tanhf(x[i]);}
}


float sigmoidf(float x){
	return 1.0f/(1.0f+expf(-x));
}
void sigmoidf(float* x,float* out,uint32_t size){
	for(int i=0;i<size;++i){out[i] = 1.0f/(1.0f+expf(-(x[i])));}
}


void softsignf(float* x,float* out,uint32_t size){
	for(int i=0;i<size;++i){out[i] = x[i]/(1.0f+fabs(x[i]));}
}

void rng_gaussian(float* x, uint32_t size, uint32_t seed) {
    uint32_t state = seed;
    uint32_t a = 1664525;
    uint32_t c = 1013904223;
    float scale = 1.0f / 4294967296.0f;

    for (uint32_t i = 0; i < size; i += 2) {
        state = a * state + c;
        float u1 = static_cast<float>(state) * scale;
        
        while (u1 == 0.0f) {
            state = a * state + c;
            u1 = static_cast<float>(state) * scale;
        }

        state = a * state + c;
        float u2 = static_cast<float>(state) * scale;

        float r = std::sqrt(-2.0f * std::log(u1));
        float theta = 6.283185307179586f * u2;

        x[i] = r * std::cos(theta);
        if (i + 1 < size) {
            x[i + 1] = r * std::sin(theta);
        }
    }
}

void forward(const float* in, const vector<float>&w1,const vector<float>&b1,
            vector<float>&h,const vector<float>&w2,const vector<float>&b2,
            vector<float>&out){

    out.resize(4*output_size);
    h.resize(4*hidden_size);

    vector<float>z1(4*hidden_size), z2(4*output_size);
    

    matmul(in,w1.data(),z1.data(), 4,hidden_size,input_size);
    add_bias(z1.data(),b1.data(),z1.data(), 4,hidden_size);

    tanhf(z1.data(),h.data(),4*hidden_size);

    matmul(h.data(),w2.data(),z2.data(), 4,output_size,hidden_size);
    add_bias(z2.data(),b2.data(),z2.data(), 4,output_size);

    sigmoidf(z2.data(),out.data(),4*output_size);
    return;
}

/*void backward(vector<float>&dz2, const vector<float>&out,const vector<float>&labels,
            ,vector<float>&dw2,const vector<float>&h,
            vector<float>&db2, vector<float>&dh,const vector<float>&w2,
            vector<float>&dz1,vector<float>&db1)*/


void backward(const vector<float>&out,const float* labels,const vector<float>&h,
            const vector<float>&w2,const float* in,
            vector<float>&dw2,vector<float>&db2,vector<float>&dw1,vector<float>&db1){

    dw2.assign(hidden_size*output_size, 0);
    db2.assign(output_size, 0);
    dw1.assign(input_size*hidden_size, 0);
    db1.assign(hidden_size, 0);

    vector<float>dz2(4*output_size), ht(hidden_size*4), w2t(output_size*hidden_size), dh(4*hidden_size);
    vector<float>xt(input_size*4),dz1(4*hidden_size);

    for(uint64_t i=0;i<4*output_size;++i){dz2[i]=(out[i]-labels[i])/4.0f;}//4.0f is batch_size

    transpose(h.data(),ht.data(),4,hidden_size);
    matmul(ht.data(),dz2.data(),dw2.data(),hidden_size,output_size,4);
    for(uint64_t i=0;i<output_size;++i){
        float s=0.0f;
        for(uint64_t n=0;n<4;++n)s+=dz2[n*output_size+i];
        db2[i]=s;
    }

    transpose(w2.data(), w2t.data(), hidden_size, output_size);
    matmul(dz2.data(),w2t.data(),dh.data(), 4,hidden_size,output_size);

    for(uint64_t i=0;i<4*hidden_size;++i){dz1[i]=dh[i]*(1.0f-h[i]*h[i]);/*derivative of tanh*/}

    transpose(in,xt.data(),4,input_size);
    matmul(xt.data(),dz1.data(),dw1.data(),input_size,hidden_size,4);

    for(uint64_t i=0;i<hidden_size;++i){
        float s=0.0f;
        for(uint64_t n=0;n<4;++n)s+=dz1[n*hidden_size+i];
        db1[i]=s;
    }
}

void update(vector<float>&w1,const vector<float>&dw1, vector<float>&b1,const vector<float>&db1,
            vector<float>&w2,const vector<float>&dw2, vector<float>&b2,const vector<float>&db2, float lr){

    for(uint64_t i=0;i<w1.size();++i){w1[i]-=lr*dw1[i];}
    for(uint64_t i=0;i<b1.size();++i){b1[i]-=lr*db1[i];}
    for(uint64_t i=0;i<w2.size();++i){w2[i]-=lr*dw2[i];}
    for(uint64_t i=0;i<b2.size();++i){b2[i]-=lr*db2[i];}

}

float bce_loss(const float* model_output, const float* labels, uint64_t batch_size){
    float loss=0;

    for(uint64_t i=0;i<batch_size;++i){
        loss-= labels[i]*logf(fminf(fmaxf(model_output[i], 1e-7f), 1.0f - 1e-7f))+(1-labels[i])*logf(1-model_output[i]);
    }
    loss/=batch_size;
    return loss;
}



int main() {
    constexpr uint32_t MAX_SEED = 10000;
    constexpr uint32_t TRAIN_EPOCHS = 10;

    using clock = std::chrono::steady_clock;

    uint32_t success_count = 0;
    double total_train_time = 0.0;
    double max_seed_time = 0.0;
    uint32_t slowest_seed = 0;

    const auto total_start = clock::now();

    cout << "XORNET SEED BRUTE FORCE\n";
    cout << "Architecture: 2 -> " << hidden_size << " -> 1\n";
    cout << "Seeds: 1 - " << MAX_SEED << "\n";
    cout << "Epochs: " << TRAIN_EPOCHS << "\n\n";

    #pragma omp parallel for
    for (uint32_t seed = 1; seed <= MAX_SEED; ++seed) {

        const auto seed_start = clock::now();

        // Allocate parameters
        vector<float> w1(input_size * hidden_size);
        vector<float> b1(hidden_size);
        vector<float> w2(hidden_size * output_size);
        vector<float> b2(output_size);

        vector<float> h(4 * hidden_size);
        vector<float> out(4 * output_size);

        vector<float> dw1(input_size * hidden_size);
        vector<float> db1(hidden_size);
        vector<float> dw2(hidden_size * output_size);
        vector<float> db2(output_size);

        // Independent initialization
        rng_gaussian(w1.data(), w1.size(), seed);
        rng_gaussian(w2.data(), w2.size(), seed + 10001);

        fill(b1.begin(), b1.end(), 0.0f);
        fill(b2.begin(), b2.end(), 0.0f);


        // Training
        for (uint32_t epoch = 0; epoch < TRAIN_EPOCHS; ++epoch) {

            // FORWARD
            forward(data_in, w1, b1, h, w2, b2, out);

            // BACKWARD
            backward(
                out, data_out, h, w2, data_in,
                dw2, db2, dw1, db1
            );

            // UPDATE
            update(
                w1, dw1, b1, db1,
                w2, dw2, b2, db2,
                lr
            );
        }

        // Stop timing this seed after training
        const auto seed_end = clock::now();

        double seed_time = std::chrono::duration<double>(
            seed_end - seed_start
        ).count();

        total_train_time += seed_time;

        if (seed_time > max_seed_time) {
            max_seed_time = seed_time;
            slowest_seed = seed;
        }

        // EVALUATE
        forward(data_in, w1, b1, h, w2, b2, out);

        float loss = bce_loss(out.data(), data_out, 4);

        int correct = 0;

        for (int i = 0; i < 4; ++i) {
            int prediction = out[i] > 0.5f ? 1 : 0;

            if (prediction == static_cast<int>(data_out[i])) {
                ++correct;
            }
        }

        // REPORT SUCCESS
        if (correct == 4) {
            ++success_count;

            cout << "[SUCCESS] Seed: " << seed
                 << " | Loss: " << loss
                 << " | Time: " << fixed << setprecision(6)
                 << seed_time << " s\n";
        }

        // PROGRESS
        if (seed % 100 == 0) {
            cout << "[PROGRESS] "
                 << seed << "/" << MAX_SEED
                 << " | Success: " << success_count
                 << " | Elapsed: " << fixed << setprecision(2)
                 << total_train_time << " s\n";
        }
    }

    const auto total_end = clock::now();

    double total_time = std::chrono::duration<double>(
        total_end - total_start
    ).count();

    // FINAL REPORT
    cout << "\n================================\n";
    cout << "BRUTE FORCE COMPLETED\n";
    cout << "Total seeds: " << MAX_SEED << "\n";
    cout << "Successful: " << success_count << "\n";
    cout << "Failed: " << MAX_SEED - success_count << "\n";

    cout << fixed << setprecision(2);

    cout << "Success rate: "
         << (100.0 * success_count / MAX_SEED)
         << "%\n";

    cout << "\n--- TIME STATISTICS ---\n";

    cout << "Total time       : " << total_time << " seconds\n";
    cout << "Training time    : " << total_train_time << " seconds\n";
    cout << "Average / seed   : " << total_train_time / MAX_SEED << " seconds\n";
    cout << "Slowest seed    : " << slowest_seed << "\n";
    cout << "Slowest time    : " << max_seed_time << " seconds\n";

    cout << "================================\n";

    return 0;
}