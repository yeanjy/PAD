// ============================================================================
// ALGORITMO GENÉTICO — VERSÃO CUDA / GPU
// ============================================================================
// Mesma lógica da base, com fitness, elitismo e reprodução rodando na GPU.
//
// Compilar (RTX 4060 = sm_89):  nvcc -O3 -arch=sm_89 genetico_cuda_v2.cu -o genetico_cuda_v2
// Rodar:                        ./genetico_cuda_v2 <arquivo.kp> [tam_populacao]
// ============================================================================
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <random>
#include <cuda_runtime.h>

using namespace std;

int NUM_ITENS = 0;
int TAM_POPULACAO = 0;
int CAPACIDADE_MOCHILA = 0;
int PENALIDADE = 0;
const int GERACOES = 200;
const double TAXA_CROSSOVER = 0.90;
const double TAXA_MUTACAO = 0.01;
const int TAM_TORNEIO = 2;
const uint64_t SEMENTE_BASE = 42;
const int TAM_POP_PADRAO = 500;        // População padrão quando não informada via CLI
const uint32_t SEMENTE_POP = 12345u;

#define CUDA_OK(chamada)                                                     \
    do {                                                                     \
        cudaError_t _e = (chamada);                                          \
        if (_e != cudaSuccess) {                                             \
            cerr << "ERRO CUDA " << cudaGetErrorString(_e)                   \
                 << " em " << __FILE__ << ":" << __LINE__ << "\n";           \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

// Gerador determinístico (splitmix64), semeado por (geração, índice). Roda tanto
// no host quanto no device e produz o mesmo resultado da versão base.
struct FastRng {
    uint64_t s;
    __host__ __device__ explicit FastRng(uint64_t seed) : s(seed) {}
    __host__ __device__ inline uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    __host__ __device__ inline int nextInt(int n) {
        return static_cast<int>(next() % static_cast<uint64_t>(n));
    }
    __host__ __device__ inline double nextDouble() {
        return (next() >> 11) * (1.0 / 9007199254740992.0);
    }
};
__host__ __device__ static inline uint64_t semente(int geracao, int indice) {
    uint64_t h = SEMENTE_BASE;
    h ^= (static_cast<uint64_t>(geracao) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
    h ^= (static_cast<uint64_t>(indice)  + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
    return h;
}

struct Item { int peso; int valor; };
struct Individuo { vector<int8_t> genes; int fitness; int pesoTotal; };

// Kernel 1 — Fitness: 1 thread por indivíduo. Genes em layout SoA (coluna = item)
// para acesso coalescido à memória.
__global__ void kFitness(const int8_t* __restrict__ genes,
                         const int* __restrict__ peso,
                         const int* __restrict__ valor,
                         int* __restrict__ outFit,
                         int* __restrict__ outPeso,
                         int pop, int nItens, int capacidade, int penalidade) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pop) return;

    int p = 0, v = 0;
    for (int j = 0; j < nItens; j++) {
        if (genes[(size_t)j * pop + i] == 1) { p += peso[j]; v += valor[j]; }
    }
    int fit;
    if (p > capacidade) {
        long long t = (long long)v - (long long)(p - capacidade) * penalidade;
        fit = t > 0 ? (int)t : 0;
    } else {
        fit = v;
    }
    outFit[i] = fit;
    outPeso[i] = p;
}

// Kernel 2 — Elitismo: redução num único bloco. Mesma regra da base: entre os
// viáveis (peso <= cap), vence o maior fitness; empate -> menor índice; se nenhum
// for viável, retorna 0.
__global__ void kElitismo(const int* __restrict__ fit, const int* __restrict__ peso,
                          int pop, int capacidade, int* __restrict__ outBest) {
    __shared__ int sFit[256];
    __shared__ int sIdx[256];
    int tid = threadIdx.x;

    int bestFit = INT_MIN, bestIdx = -1;
    for (int i = tid; i < pop; i += blockDim.x) {
        bool candidato = (peso[i] <= capacidade);   // apenas indivíduos VIÁVEIS
        if (candidato) {
            int f = fit[i];
            if (f > bestFit) { bestFit = f; bestIdx = i; } 
        }
    }
    sFit[tid] = bestFit; sIdx[tid] = bestIdx;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            int f2 = sFit[tid + s], i2 = sIdx[tid + s];
            int f1 = sFit[tid],     i1 = sIdx[tid];
            bool take;
            if (i2 < 0)            take = false;
            else if (i1 < 0)       take = true;
            else if (f2 > f1)      take = true;
            else if (f2 == f1 && i2 < i1) take = true;
            else                   take = false;
            if (take) { sFit[tid] = f2; sIdx[tid] = i2; }
        }
        __syncthreads();
    }
    if (tid == 0) {
        int idx = (sIdx[0] >= 0) ? sIdx[0] : 0;
        outBest[0] = idx;
        outBest[1] = fit[idx];
        outBest[2] = peso[idx];
    }
}

// Kernel 3 — copia o elite intacto para a coluna 0 da nova população.
__global__ void kEliteCopy(const int8_t* __restrict__ gOld, int8_t* __restrict__ gNew,
                           const int* __restrict__ best, int pop, int nItens) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nItens) return;
    int idx = best[0];
    gNew[(size_t)j * pop + 0] = gOld[(size_t)j * pop + idx];
}

// Seleção por torneio binário no device (2 sorteios, igual à base).
__device__ inline int torneioDev(const int* __restrict__ fit, int pop, FastRng& rng) {
    int melhorIdx = rng.nextInt(pop);
    for (int t = 1; t < TAM_TORNEIO; t++) {
        int idx = rng.nextInt(pop);
        if (fit[idx] > fit[melhorIdx]) melhorIdx = idx;
    }
    return melhorIdx;
}

// Kernel 4 — Reprodução: 1 thread por par de filhos. Segue exatamente a ordem de
// sorteios da base: torneio(p1), torneio(p2), nextDouble (crossover), nextInt
// (corte, se cruzar) e nextDouble por gene na mutação de cada filho.
__global__ void kReproducao(const int8_t* __restrict__ gOld, int8_t* __restrict__ gNew,
                            const int* __restrict__ fit, int pop, int nItens, int g,
                            double pc, double pm) {
    int par = blockIdx.x * blockDim.x + threadIdx.x;
    int i = 1 + par * 2; 
    if (i >= pop) return;

    FastRng rng(semente(g, i));
    int p1 = torneioDev(fit, pop, rng);
    int p2 = torneioDev(fit, pop, rng);

    // Corte em [1, nItens-1]; sem cruzamento, o filho herda do pai primário.
    int corte = nItens;
    if (rng.nextDouble() < pc) corte = 1 + rng.nextInt(nItens - 1);

    // Mutação do filho 1 e depois do filho 2 (mesma ordem da base).
    for (int j = 0; j < nItens; j++) {
        int8_t base = (j < corte) ? gOld[(size_t)j * pop + p1] : gOld[(size_t)j * pop + p2];
        if (rng.nextDouble() < pm) base = (int8_t)(1 - base);
        gNew[(size_t)j * pop + i] = base;
    }
    if (i + 1 < pop) {
        for (int j = 0; j < nItens; j++) {
            int8_t base = (j < corte) ? gOld[(size_t)j * pop + p2] : gOld[(size_t)j * pop + p1];
            if (rng.nextDouble() < pm) base = (int8_t)(1 - base);
            gNew[(size_t)j * pop + (i + 1)] = base;
        }
    }
}

static inline int lerInt(FILE* f) {
    int c = getc_unlocked(f);
    while (c == ' ' || c == '\n' || c == '\r' || c == '\t') c = getc_unlocked(f);
    int sinal = 1;
    if (c == '-') { sinal = -1; c = getc_unlocked(f); }
    int x = 0;
    while (c >= '0' && c <= '9') { x = x * 10 + (c - '0'); c = getc_unlocked(f); }
    return x * sinal;
}

void carregarEntrada(const char* nomeArquivo, vector<Item>& itens, vector<Individuo>& populacao) {
    FILE* f = fopen(nomeArquivo, "r");
    if (!f) {
        cerr << "ERRO: nao foi possivel abrir a instancia KPLib '" << nomeArquivo << "'.\n";
        exit(1);
    }
    // FORMATO KPLib (.kp): n, c, depois n linhas "valor peso" (p_i w_i).
    NUM_ITENS = lerInt(f);
    CAPACIDADE_MOCHILA = lerInt(f);
    if (NUM_ITENS < 3 || CAPACIDADE_MOCHILA <= 0) {
        cerr << "ERRO: cabecalho KPLib invalido (itens=" << NUM_ITENS
             << ", capacidade=" << CAPACIDADE_MOCHILA << ").\n";
        exit(1);
    }
    itens.resize(NUM_ITENS);
    int maxValor = 1;
    for (int j = 0; j < NUM_ITENS; j++) {
        itens[j].valor = lerInt(f);   // KPLib: p_i (valor) primeiro
        itens[j].peso  = lerInt(f);   // depois w_i (peso)
        if (itens[j].valor > maxValor) maxValor = itens[j].valor;
    }
    fclose(f);
    PENALIDADE = maxValor;
    populacao.resize(TAM_POPULACAO);
    std::mt19937 rngPop(SEMENTE_POP);
    for (int i = 0; i < TAM_POPULACAO; i++) {
        populacao[i].genes.resize(NUM_ITENS);
        for (int j = 0; j < NUM_ITENS; j++)
            populacao[i].genes[j] = static_cast<int8_t>(rngPop() & 1u);
    }
}

int main(int argc, char* argv[]) {
    if (argc < 2) { cerr << "USO: " << argv[0] << " <arquivo.kp> [tam_populacao]\n"; return 1; }
    TAM_POPULACAO = (argc >= 3) ? atoi(argv[2]) : TAM_POP_PADRAO;
    if (TAM_POPULACAO <= 0) TAM_POPULACAO = TAM_POP_PADRAO;

    vector<Item> itens;
    vector<Individuo> populacao;
    carregarEntrada(argv[1], itens, populacao);

    const int pop = TAM_POPULACAO;
    const int nItens = NUM_ITENS;
    const size_t bytesGenes = (size_t)pop * nItens * sizeof(int8_t);

    vector<int> h_peso(nItens), h_valor(nItens);
    for (int j = 0; j < nItens; j++) { h_peso[j] = itens[j].peso; h_valor[j] = itens[j].valor; }

    int8_t *d_genes = nullptr, *d_genesNew = nullptr;
    int *d_peso = nullptr, *d_valor = nullptr, *d_fit = nullptr, *d_pesoTot = nullptr, *d_best = nullptr;
    CUDA_OK(cudaMalloc(&d_genes,    bytesGenes));
    CUDA_OK(cudaMalloc(&d_genesNew, bytesGenes));
    CUDA_OK(cudaMalloc(&d_peso,     nItens * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_valor,    nItens * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_fit,      pop * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_pesoTot,  pop * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_best,     3 * sizeof(int)));

    CUDA_OK(cudaMemcpy(d_peso,  h_peso.data(),  nItens * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_valor, h_valor.data(), nItens * sizeof(int), cudaMemcpyHostToDevice));

    vector<int8_t> h_soa(bytesGenes);
    for (int i = 0; i < pop; i++) {
        const int8_t* gi = populacao[i].genes.data();
        for (int j = 0; j < nItens; j++) h_soa[(size_t)j * pop + i] = gi[j];
    }
    CUDA_OK(cudaMemcpy(d_genes, h_soa.data(), bytesGenes, cudaMemcpyHostToDevice));

    const int BLOCO = 256;
    const int gridFit   = (pop + BLOCO - 1) / BLOCO;
    const int gridGenes = (nItens + BLOCO - 1) / BLOCO;
    const int numPares  = pop / 2;
    const int gridParas = (numPares + BLOCO - 1) / BLOCO;

    int melhorFitnessGeral = 0, melhorPesoGeral = 0;
    int h_best[3];

    cudaDeviceSynchronize();
    auto inicio = chrono::high_resolution_clock::now();

    for (int g = 0; g < GERACOES; g++) {
        // 1) Fitness na GPU (população residente em d_genes).
        kFitness<<<gridFit, BLOCO>>>(d_genes, d_peso, d_valor, d_fit, d_pesoTot,
                                     pop, nItens, CAPACIDADE_MOCHILA, PENALIDADE);
        CUDA_OK(cudaGetLastError());

        // 2) Elitismo na GPU -> d_best = {idx, fit, peso}.
        kElitismo<<<1, BLOCO>>>(d_fit, d_pesoTot, pop, CAPACIDADE_MOCHILA, d_best);
        CUDA_OK(cudaGetLastError());

        // Única transferência por geração: 3 inteiros do elite (12 bytes).
        CUDA_OK(cudaMemcpy(h_best, d_best, 3 * sizeof(int), cudaMemcpyDeviceToHost));
        if (h_best[1] > melhorFitnessGeral && h_best[2] <= CAPACIDADE_MOCHILA) {
            melhorFitnessGeral = h_best[1];
            melhorPesoGeral    = h_best[2];
        }

        // 3) Elite intacto na coluna 0 da nova população.
        kEliteCopy<<<gridGenes, BLOCO>>>(d_genes, d_genesNew, d_best, pop, nItens);
        CUDA_OK(cudaGetLastError());

        // 4) Reprodução na GPU (seleção + crossover + mutação), determinística.
        kReproducao<<<gridParas, BLOCO>>>(d_genes, d_genesNew, d_fit, pop, nItens, g,
                                          TAXA_CROSSOVER, TAXA_MUTACAO);
        CUDA_OK(cudaGetLastError());

        // 5) A nova população passa a ser a corrente (troca de ponteiros, sem cópia).
        std::swap(d_genes, d_genesNew);
    }

    CUDA_OK(cudaDeviceSynchronize());
    auto fim = chrono::high_resolution_clock::now();
    chrono::duration<double, std::milli> tempo = fim - inicio;

    cout << melhorFitnessGeral << " " << melhorPesoGeral << " " << tempo.count() << "\n";

    cudaFree(d_genes); cudaFree(d_genesNew); cudaFree(d_peso); cudaFree(d_valor);
    cudaFree(d_fit); cudaFree(d_pesoTot); cudaFree(d_best);
    return 0;
}
