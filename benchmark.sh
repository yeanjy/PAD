#!/usr/bin/env bash
# =============================================================================
# Cada combinacao (algoritmo, instancia) e submetida a REPS execucoes independentes
# (padrao = 100). Reporta-se:
#   - TEMPO MEDIO (ms) e DESVIO PADRAO (ms)  -> wall-clock do laco geracional
#   - SPEEDUP absoluto   S = T_base / T_par
#   - EFICIENCIA paralela E = S / p   (p = nº de threads de CPU; nao se aplica a GPU)
#
# USO:
#   ./benchmark.sh                       # REPS=100, n=1000..10000, 3 classes
#   REPS=10 ./benchmark.sh               # ajusta nº de execucoes
#   P_THREADS=12 ./benchmark.sh          # define p usado na eficiencia (padrao=nproc)
#   SIZES="1000 5000 10000" ./benchmark.sh   # dimensoes (itens)
#   CLASSES="unc strong" ./benchmark.sh  # subconjunto de classes
#   POPS="500 1000 2000" ./benchmark.sh  # tamanhos de populacao testados por categoria
#   RID=R01000 ./benchmark.sh            # faixa de coeficientes do KPLib (R01000|R10000)
#   SEEDID=s000 ./benchmark.sh           # instancia (semente) escolhida em cada pasta
#   KPLIB=./kplib ./benchmark.sh         # raiz do repositorio KPLib
# =============================================================================
set -u

REPS="${REPS:-100}"
POPS="${POPS:-500 1000 2000}"
SIZES="${SIZES:-1000 2000 5000 10000}"
CLASSES="${CLASSES:-unc weak strong}"
P_THREADS="${P_THREADS:-$(nproc 2>/dev/null || echo 1)}"
KPLIB="${KPLIB:-./kplib}"
RID="${RID:-R01000}"
SEEDID="${SEEDID:-s000}"
RESULTS="${RESULTS:-resultados.txt}"

ALGOS=(
  "Base:genetico_base"
  "OpenMP:genetico_openmp"
  "TBB:genetico_tbb"
)

# Mapeia o rotulo da classe -> diretorio do KPLib
classe_dir() {
  case "$1" in
    unc)    echo "00Uncorrelated" ;;
    weak)   echo "01WeaklyCorrelated" ;;
    strong) echo "02StronglyCorrelated" ;;
    *)      echo "" ;;
  esac
}

if [ -t 1 ]; then
  BOLD=$(tput bold); DIM=$(tput dim); RESET=$(tput sgr0)
  GREEN=$(tput setaf 2); CYAN=$(tput setaf 6); YELLOW=$(tput setaf 3); RED=$(tput setaf 1)
else
  BOLD=""; DIM=""; RESET=""; GREEN=""; CYAN=""; YELLOW=""; RED=""
fi
info() { echo "${CYAN}==>${RESET} $*"; }
ok()   { echo "${GREEN}OK${RESET}  $*"; }
warn() { echo "${YELLOW}!! ${RESET} $*"; }
erro() { echo "${RED}ERRO${RESET} $*" >&2; }

# Compilacao
info "${BOLD}Compilando versoes${RESET}"
compilar() {
  local desc="$1"; shift
  echo -n "    ${desc} ... "
  if "$@" 2>/tmp/ga_build_err; then echo "${GREEN}ok${RESET}";
  else echo "${RED}falhou${RESET}"; cat /tmp/ga_build_err >&2; exit 1; fi
}

compilar "base"   g++ -O3 -std=c++17 genetico.cpp                 -o genetico_base
compilar "openmp" g++ -O3 -std=c++17 -fopenmp genetico_openmp.cpp -o genetico_openmp
compilar "tbb"    g++ -O3 -std=c++17 genetico_tbb.cpp             -o genetico_tbb -ltbb

CUDA_DISPONIVEL=0
if command -v nvcc >/dev/null 2>&1 && [ -f genetico_cuda.cu ]; then
  ARCH="sm_89"
  if command -v nvidia-smi >/dev/null 2>&1; then
    CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')"
    [ -n "$CAP" ] && ARCH="sm_${CAP}"
  fi
  compilar "cuda (${ARCH})" nvcc -O3 -arch="$ARCH" genetico_cuda.cu -o genetico_cuda
  ALGOS+=("CUDA:genetico_cuda")
  CUDA_DISPONIVEL=1
else
  warn "nvcc nao encontrado — versao CUDA sera ignorada (apenas CPU)"
fi
echo

# Localizacao das instancias KPLib
info "${BOLD}Selecionando instancias KPLib${RESET} (raiz=${KPLIB}, faixa=${RID}, semente=${SEEDID}, pops=${POPS})"
kp_de() {
  local cdir; cdir="$(classe_dir "$1")"
  printf '%s/%s/%s/%s/%s.kp' "$KPLIB" "$cdir" "$(printf 'n%05d' "$2")" "$RID" "$SEEDID"
}

faltou_kp=0
for classe in $CLASSES; do
  [ -n "$(classe_dir "$classe")" ] || { erro "classe invalida: $classe"; exit 1; }
  for n in $SIZES; do
    kpfile="$(kp_de "$classe" "$n")"
    if [ -f "$kpfile" ]; then ok "$kpfile";
    else warn "instancia ausente: $kpfile (classe=$classe, n=$n) — sera ignorada"; faltou_kp=1; fi
  done
done
[ "$faltou_kp" -eq 1 ] && warn "Algumas instancias do KPLib nao foram encontradas; verifique a raiz '${KPLIB}'."
echo

# Execucao e coleta
stats() {
  echo "$1" | awk '{
    n=NF; s=0; for(i=1;i<=n;i++) s+=$i; m=s/n;
    v=0; for(i=1;i<=n;i++){d=$i-m; v+=d*d;}
    sd=(n>1)? sqrt(v/(n-1)) : 0;
    printf "%.3f %.3f", m, sd;
  }'
}

# Cabecalho do relatorio em arquivo
: > "$RESULTS"
{
  echo "# Benchmark AG paralelo — instancias REAIS do KPLib (.kp lido nativamente)"
  echo "# Data: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "# REPS=${REPS}  POPS=${POPS}  P_THREADS=${P_THREADS}  RID=${RID}  SEEDID=${SEEDID}  GERACOES=200"
  echo "# Colunas: CLASSE N POP ALGO MEDIA_ms DP_ms SPEEDUP EFIC VALOR PESO"
} >> "$RESULTS"

info "${BOLD}Executando benchmark${RESET} (REPS=${REPS}, p=${P_THREADS} threads p/ eficiencia, ordem ALTERNADA)"
echo

printf "%-8s %-6s %-6s %-8s %12s %10s %9s %7s %12s %12s\n" \
  "CLASSE" "N" "POP" "ALGO" "MEDIA(ms)" "DP(ms)" "SPEEDUP" "EFIC" "VALOR" "PESO"
printf "%s\n" "------------------------------------------------------------------------------------------------------------"

num_algos=${#ALGOS[@]}

for classe in $CLASSES; do
  for n in $SIZES; do
    kpfile="$(kp_de "$classe" "$n")"
    [ -f "$kpfile" ] || continue

    # Para a MESMA categoria (classe, n), repete-se todo o experimento variando o
    # tamanho da populacao definido em POPS
    for POP in $POPS; do
      tempos_acc=(); valor_alg=(); peso_alg=()
      for ((ai=0; ai<num_algos; ai++)); do
        tempos_acc[$ai]=""; valor_alg[$ai]=""; peso_alg[$ai]=""
      done

      for ((k=0; k<REPS; k++)); do
        for ((ai=0; ai<num_algos; ai++)); do
          IFS=':' read -r alabel abin <<< "${ALGOS[$ai]}"
          [ -x "./$abin" ] || continue
          read -r v p tms < <(./"$abin" "$kpfile" "$POP")
          tempos_acc[$ai]+="$tms "
          valor_alg[$ai]="$v"; peso_alg[$ai]="$p"
        done
      done

      # Agregacao: media/desvio por algoritmo e calculo de speedup/eficiencia.
      base_media=""
      for ((ai=0; ai<num_algos; ai++)); do
        IFS=':' read -r alabel abin <<< "${ALGOS[$ai]}"
        [ -x "./$abin" ] || { erro "binario $abin nao encontrado"; continue; }

        read -r media desvio < <(stats "${tempos_acc[$ai]}")
        valor="${valor_alg[$ai]}"; peso="${peso_alg[$ai]}"

        if [ "$alabel" = "Base" ]; then
          base_media="$media"; speedup="1.00x"; efic="-"
        else
          speedup="$(awk "BEGIN{ if ($media>0) printf \"%.2fx\", $base_media/$media; else printf \"-\" }")"
          if [ "$alabel" = "CUDA" ]; then
            efic="-"   # nao se aplica a milhares de cores de GPU
          else
            efic="$(awk "BEGIN{ if ($media>0) printf \"%.2f\", ($base_media/$media)/$P_THREADS; else printf \"-\" }")"
          fi
        fi

        printf "%-8s %-6s %-6s %-8s %12s %10s %9s %7s %12s %12s\n" \
          "$classe" "$n" "$POP" "$alabel" "$media" "$desvio" "$speedup" "$efic" "$valor" "$peso"
        printf "%s %s %s %s %s %s %s %s %s %s\n" \
          "$classe" "$n" "$POP" "$alabel" "$media" "$desvio" "$speedup" "$efic" "$valor" "$peso" >> "$RESULTS"
      done
      printf "%s\n" "------------------------------------------------------------------------------------------------------------"
    done
  done
done

echo
ok "Benchmark concluido. Resultados salvos em '${RESULTS}'."
echo "${DIM}MEDIA/DP   = tempo medio e desvio padrao do wall-clock sobre ${REPS} execucoes.${RESET}"
echo "${DIM}SPEEDUP    = T_base / T_paralelo.   EFIC = SPEEDUP / p  (p=${P_THREADS}).${RESET}"