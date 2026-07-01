// ============================================================================
// ALGORITMO GENÉTICO — VERSÃO BASE (SEQUENCIAL)
// ============================================================================
// Baseline sequencial usado para medir o speedup das versões OpenMP, TBB e CUDA.
//
// Compilar:  g++ -O3 -std=c++17 genetico_v2.cpp -o genetico_base_v2
// Rodar:     ./genetico_base_v2 <arquivo.kp> [tam_populacao]   (instância KPLib)
// ============================================================================
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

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

// Gerador aleatório determinístico (splitmix64). A semente vem do par
// (geração, índice), sem depender de thread nem ordem de execução — por isso
// todas as versões produzem o mesmo resultado. Rápido: O(1) por chamada.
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

struct Individuo {
    vector<int8_t> genes;
    int fitness;
    int pesoTotal;
};

// Avalia o fitness de toda a população (soma valor/peso dos genes ativos).
// É a etapa mais pesada — a que as outras versões paralelizam.
void calcularFitness(vector<Individuo>& populacao, const vector<Item>& itens) {
    for (int i = 0; i < TAM_POPULACAO; i++) {
        int peso = 0, valor = 0;
        for (int j = 0; j < NUM_ITENS; j++) {
            if (populacao[i].genes[j] == 1) {
                peso += itens[j].peso;
                valor += itens[j].valor;
            }
        }
        // Estourou a capacidade: penaliza proporcional ao excesso. Conta em 64 bits
        // porque, com muitos itens, excesso * PENALIDADE não caberia num int.
        if (peso > CAPACIDADE_MOCHILA) {
            long long excesso = peso - CAPACIDADE_MOCHILA;
            long long penalizado = static_cast<long long>(valor) - excesso * PENALIDADE;
            populacao[i].fitness = penalizado > 0 ? static_cast<int>(penalizado) : 0;
        } else {
            populacao[i].fitness = valor;
        }
        populacao[i].pesoTotal = peso;
    }
}

// Seleção por torneio binário: sorteia TAM_TORNEIO indivíduos e devolve o melhor.
int selecaoTorneio(const vector<Individuo>& populacao, FastRng& rng) {
    int melhorIdx = rng.nextInt(TAM_POPULACAO);
    for (int i = 1; i < TAM_TORNEIO; i++) {
        int idx = rng.nextInt(TAM_POPULACAO);
        if (populacao[idx].fitness > populacao[melhorIdx].fitness) melhorIdx = idx;
    }
    return melhorIdx;
}

// Gera um par de filhos: cruzamento de ponto único (p_c) + mutação bit-flip (p_m),
// escritos direto no buffer de destino (double buffering). A ordem das chamadas ao
// RNG (1 nextDouble, 1 nextInt no corte, p_m por gene) é a mesma em todas as
// versões, o que garante o determinismo. Corte em [1, NUM_ITENS-1]; sem cruzamento,
// o filho herda inteiro do pai primário.
static inline void reproduzirPar(const vector<Individuo>& pop, int p1, int p2,
                                 Individuo& filho1, Individuo* filho2, FastRng& rng) {
    int corte = NUM_ITENS;
    if (rng.nextDouble() < TAXA_CROSSOVER) corte = 1 + rng.nextInt(NUM_ITENS - 1);

    const int8_t* g1 = pop[p1].genes.data();
    const int8_t* g2 = pop[p2].genes.data();

    // Filho 1: g1 até o corte, g2 depois, com mutação gene a gene.
    int8_t* o1 = filho1.genes.data();
    for (int j = 0; j < NUM_ITENS; j++) {
        int8_t b = (j < corte) ? g1[j] : g2[j];
        if (rng.nextDouble() < TAXA_MUTACAO) b = static_cast<int8_t>(1 - b);
        o1[j] = b;
    }
    // Filho 2 é o espelho, gerado só se houver slot (população ímpar). Sem RNG extra.
    if (filho2) {
        int8_t* o2 = filho2->genes.data();
        for (int j = 0; j < NUM_ITENS; j++) {
            int8_t b = (j < corte) ? g2[j] : g1[j];
            if (rng.nextDouble() < TAXA_MUTACAO) b = static_cast<int8_t>(1 - b);
            o2[j] = b;
        }
    }
}

// Elitismo: retorna o melhor indivíduo viável (peso <= W); empate -> menor índice;
// fallback ao índice 0 se nenhum for viável. Custo O(pop), desprezível.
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

// Lê a instância no formato KPLib (.kp): n, capacidade W e n pares "valor peso".
// A população inicial NÃO vem do arquivo — é gerada aqui de forma determinística
// (mesma semente em todas as versões), garantindo reprodutibilidade total.
static inline int lerInt(FILE* f) {
    int c = getc_unlocked(f);
    while (c == ' ' || c == '\n' || c == '\r' || c == '\t') c = getc_unlocked(f);
    int sinal = 1;
    if (c == '-') { sinal = -1; c = getc_unlocked(f); }
    int x = 0;
    while (c >= '0' && c <= '9') { x = x * 10 + (c - '0'); c = getc_unlocked(f); }
    return x * sinal;
}

// FORMATO NATIVO KPLib (.kp): n, c (capacidade), depois n pares "p_i w_i".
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
        itens[j].valor = lerInt(f);   // KPLib: p_i (valor/lucro) vem primeiro
        itens[j].peso  = lerInt(f);   // seguido de w_i (peso)
        if (itens[j].valor > maxValor) maxValor = itens[j].valor;
    }
    fclose(f);
    // Penalidade = maior valor de item, tornando toda solução inviável pior que
    // qualquer viável.
    PENALIDADE = maxValor;
    // População inicial determinística (mesma semente + mt19937 em todas as versões).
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

    // Double buffering: dois buffers pré-alocados. A cada geração só trocamos os
    // ponteiros, sem nenhuma alocação dentro do laço evolutivo.
    vector<Individuo> bufferB(TAM_POPULACAO);
    for (int i = 0; i < TAM_POPULACAO; i++) {
        bufferB[i].genes.resize(NUM_ITENS);
        bufferB[i].fitness = 0;
        bufferB[i].pesoTotal = 0;
    }
    vector<Individuo>* cur = &populacao;
    vector<Individuo>* nxt = &bufferB;

    // Cronômetro: mede apenas o laço geracional (exclui o I/O de disco).
    auto inicio = chrono::high_resolution_clock::now();

    for (int g = 0; g < GERACOES; g++) {
        // Fitness primeiro: exceto o slot 0 (elite), os campos fitness/pesoTotal
        // dos demais ainda são "lixo" do buffer e precisam ser recalculados antes
        // de qualquer leitura (elitismo, torneio).
        calcularFitness(*cur, itens);

        // Elitismo: melhor viável (peso <= W); empate -> menor índice; senão 0.
        int melhorIdx = selecionarElite(*cur);

        if ((*cur)[melhorIdx].fitness > melhorFitnessGeral &&
            (*cur)[melhorIdx].pesoTotal <= CAPACIDADE_MOCHILA) {
            melhorFitnessGeral = (*cur)[melhorIdx].fitness;
            melhorPesoGeral = (*cur)[melhorIdx].pesoTotal;
        }

        // Copia o elite intacto para o slot 0 (std::copy, sem alocação nova).
        std::copy((*cur)[melhorIdx].genes.begin(), (*cur)[melhorIdx].genes.end(),
                  (*nxt)[0].genes.begin());
        (*nxt)[0].fitness   = (*cur)[melhorIdx].fitness;
        (*nxt)[0].pesoTotal = (*cur)[melhorIdx].pesoTotal;

        for (int i = 1; i < TAM_POPULACAO; i += 2) {
            FastRng rng(semente(g, i));
            int p1 = selecaoTorneio(*cur, rng);
            int p2 = selecaoTorneio(*cur, rng);
            reproduzirPar(*cur, p1, p2, (*nxt)[i],
                          (i + 1 < TAM_POPULACAO) ? &(*nxt)[i + 1] : nullptr, rng);
        }
        std::swap(cur, nxt);
    }

    auto fim = chrono::high_resolution_clock::now();
    chrono::duration<double, std::milli> tempo = fim - inicio;

    cout << melhorFitnessGeral << " " << melhorPesoGeral << " " << tempo.count() << "\n";
    return 0;
}
