// ============================================================================
// ALGORITMO GENÉTICO — VERSÃO Intel oneTBB
// ============================================================================
// Mesma lógica da base, paralelizada com a Intel oneTBB no lugar do OpenMP.
//
// Compilar:  g++ -O3 -std=c++17 genetico_tbb_v2.cpp -o genetico_tbb_v2 -ltbb
// Rodar:     ./genetico_tbb_v2 <arquivo.kp> [tam_populacao]   (instância KPLib)
// ============================================================================
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>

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

struct FastRng {
    uint64_t s;
    explicit FastRng(uint64_t seed) : s(seed) {}
    inline uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline int nextInt(int n) { return static_cast<int>(next() % static_cast<uint64_t>(n)); }
    inline double nextDouble() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

static inline uint64_t semente(int geracao, int indice) {
    uint64_t h = SEMENTE_BASE;
    h ^= (static_cast<uint64_t>(geracao) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
    h ^= (static_cast<uint64_t>(indice)  + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
    return h;
}

struct Item { int peso; int valor; };
struct Individuo { vector<int8_t> genes; int fitness; int pesoTotal; };

// Fitness em paralelo via tbb::parallel_for. A TBB divide a população em blocos
// e os distribui entre as threads com work-stealing.
void calcularFitness(vector<Individuo>& populacao, const vector<Item>& itens) {
    tbb::parallel_for(
        tbb::blocked_range<int>(0, TAM_POPULACAO),
        [&](const tbb::blocked_range<int>& r) {
            for (int i = r.begin(); i < r.end(); i++) {
                int peso = 0, valor = 0;
                for (int j = 0; j < NUM_ITENS; j++) {
                    if (populacao[i].genes[j] == 1) {
                        peso += itens[j].peso;
                        valor += itens[j].valor;
                    }
                }
                if (peso > CAPACIDADE_MOCHILA) {
                    long long excesso = peso - CAPACIDADE_MOCHILA;
                    long long penalizado = static_cast<long long>(valor) - excesso * PENALIDADE;
                    populacao[i].fitness = penalizado > 0 ? static_cast<int>(penalizado) : 0;
                } else {
                    populacao[i].fitness = valor;
                }
                populacao[i].pesoTotal = peso;
            }
        });
}

int selecaoTorneio(const vector<Individuo>& populacao, FastRng& rng) {
    int melhorIdx = rng.nextInt(TAM_POPULACAO);
    for (int i = 1; i < TAM_TORNEIO; i++) {
        int idx = rng.nextInt(TAM_POPULACAO);
        if (populacao[idx].fitness > populacao[melhorIdx].fitness) melhorIdx = idx;
    }
    return melhorIdx;
}

// Gera um par de filhos: cruzamento de ponto único (p_c) + mutação bit-flip (p_m).
// Mesma ordem de RNG da base (1 nextDouble, 1 nextInt no corte, p_m por gene), o
// que mantém o resultado idêntico. Filho 2 só é gerado se houver slot.
static inline void reproduzirPar(const vector<Individuo>& pop, int p1, int p2,
                                 Individuo& filho1, Individuo* filho2, FastRng& rng) {
    int corte = NUM_ITENS;
    if (rng.nextDouble() < TAXA_CROSSOVER) corte = 1 + rng.nextInt(NUM_ITENS - 1);

    const int8_t* g1 = pop[p1].genes.data();
    const int8_t* g2 = pop[p2].genes.data();

    int8_t* o1 = filho1.genes.data();
    for (int j = 0; j < NUM_ITENS; j++) {
        int8_t b = (j < corte) ? g1[j] : g2[j];
        if (rng.nextDouble() < TAXA_MUTACAO) b = static_cast<int8_t>(1 - b);
        o1[j] = b;
    }
    if (filho2) {
        int8_t* o2 = filho2->genes.data();
        for (int j = 0; j < NUM_ITENS; j++) {
            int8_t b = (j < corte) ? g2[j] : g1[j];
            if (rng.nextDouble() < TAXA_MUTACAO) b = static_cast<int8_t>(1 - b);
            o2[j] = b;
        }
    }
}

// Elitismo (serial, O(pop)): melhor viável (peso <= W); empate -> menor índice;
// senão 0. Mantido serial como na base/OpenMP, concentrando o paralelismo em
// fitness e reprodução — o que também torna a comparação OpenMP x TBB mais justa.
int selecionarElite(const vector<Individuo>& populacao) {
    int melhorIdx = -1;
    for (int i = 0; i < TAM_POPULACAO; i++) {
        if (populacao[i].pesoTotal <= CAPACIDADE_MOCHILA) {
            if (melhorIdx < 0 || populacao[i].fitness > populacao[melhorIdx].fitness)
                melhorIdx = i;
        }
    }
    return (melhorIdx < 0) ? 0 : melhorIdx;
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
        itens[j].valor = lerInt(f);   // no KPLib, o valor (p_i) vem primeiro
        itens[j].peso  = lerInt(f);   // e o peso (w_i) logo em seguida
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

    int melhorFitnessGeral = 0, melhorPesoGeral = 0;

    vector<Individuo> bufferB(TAM_POPULACAO);
    for (int i = 0; i < TAM_POPULACAO; i++) {
        bufferB[i].genes.resize(NUM_ITENS);
        bufferB[i].fitness = 0;
        bufferB[i].pesoTotal = 0;
    }
    vector<Individuo>* cur = &populacao;
    vector<Individuo>* nxt = &bufferB;

    auto inicio = chrono::high_resolution_clock::now();

    for (int g = 0; g < GERACOES; g++) {
        vector<Individuo>& curR = *cur;
        vector<Individuo>& nxtR = *nxt;

        calcularFitness(curR, itens);

        int melhorIdx = selecionarElite(curR);

        if (curR[melhorIdx].fitness > melhorFitnessGeral &&
            curR[melhorIdx].pesoTotal <= CAPACIDADE_MOCHILA) {
            melhorFitnessGeral = curR[melhorIdx].fitness;
            melhorPesoGeral = curR[melhorIdx].pesoTotal;
        }

        // Copia o elite intacto para o slot 0.
        std::copy(curR[melhorIdx].genes.begin(), curR[melhorIdx].genes.end(),
                  nxtR[0].genes.begin());
        nxtR[0].fitness   = curR[melhorIdx].fitness;
        nxtR[0].pesoTotal = curR[melhorIdx].pesoTotal;

        // Reprodução em paralelo, iterando sobre os slots de par (índices ímpares).
        const int numPares = TAM_POPULACAO / 2;
        tbb::parallel_for(
            tbb::blocked_range<int>(0, numPares),
            [&](const tbb::blocked_range<int>& r) {
                for (int p = r.begin(); p < r.end(); p++) {
                    int i = 1 + p * 2;
                    if (i >= TAM_POPULACAO) continue;
                    FastRng rng(semente(g, i));
                    int p1 = selecaoTorneio(curR, rng);
                    int p2 = selecaoTorneio(curR, rng);
                    reproduzirPar(curR, p1, p2, nxtR[i],
                                  (i + 1 < TAM_POPULACAO) ? &nxtR[i + 1] : nullptr, rng);
                }
            });

        std::swap(cur, nxt);
    }

    auto fim = chrono::high_resolution_clock::now();
    chrono::duration<double, std::milli> tempo = fim - inicio;

    cout << melhorFitnessGeral << " " << melhorPesoGeral << " " << tempo.count() << "\n";
    return 0;
}
