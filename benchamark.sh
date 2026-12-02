#!/usr/bin/env bash
# Heavy GuideLLM benchmark for KServe qwen25-05b (synthetic data, no dataset needed).
# Usage:  ./guidellm_heavy_benchmark.sh [all|ramp|soak|rate|sweep]
set -euo pipefail

TARGET="${TARGET:-http://localhost:8080/openai}"
MODEL="${MODEL:-qwen2.5-0.5b-instruct}"
TOKENIZER="${TOKENIZER:-Qwen/Qwen2.5-0.5B-Instruct}"
OUT="${OUT:-resultsv2}"
STAGE="${1:-all}"
mkdir -p "$OUT"

# 0) Port-forward (skip if you already have one running on 8080)
if ! curl -s -o /dev/null --max-time 3 "${TARGET}/v1/models"; then
  echo ">> starting port-forward svc/qwen25-05b-predictor -> localhost:8080"
  kubectl -n llm-demo port-forward svc/qwen25-05b-predictor 8080:80 >/dev/null 2>&1 &
  PF=$!
  trap 'kill $PF 2>/dev/null || true' EXIT
  sleep 4
fi

# 1) Warm-up (small, ignored in the analysis)
echo ">> warm-up"
for i in 1 2 3; do
  curl -s "${TARGET}/v1/chat/completions" -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}" >/dev/null
done

BACKEND="kind=openai_http,target=${TARGET},model=${MODEL},validate_backend=false"
TOK="kind=huggingface_auto,model=${TOKENIZER}"
# Mixed lengths: mean 512 in / 256 out with variance, like real chat traffic
DATA="kind=synthetic_text,prompt_tokens=512,prompt_tokens_stdev=128,prompt_tokens_min=64,output_tokens=256,output_tokens_stdev=64,output_tokens_min=16"

run_ramp() {   # fixed concurrency ladder: finds where latency bends
  guidellm run --backend "$BACKEND" --tokenizer "$TOK" --data "$DATA" \
    --profile kind=concurrent \
    --override profile.streams 8,16,32,64,128,256 \
    --constraint kind=max_duration,seconds=120 \
    --output kind=json,path=$OUT/ramp.json \
    --output kind=csv,path=$OUT/ramp.csv \
    --output kind=html,path=$OUT/ramp.html \
    --output kind=plot,path=$OUT/ramp.png
}

run_soak() {   # sustained max pressure, 10 minutes: watch VRAM, temp, power, KV cache
  guidellm run --backend "$BACKEND" --tokenizer "$TOK" --data "$DATA" \
    --profile kind=throughput,max_concurrency=256 \
    --constraint kind=max_duration,seconds=600 \
    --output kind=json,path=$OUT/soak.json \
    --output kind=csv,path=$OUT/soak.csv \
    --output kind=html,path=$OUT/soak.html
}

run_rate() {   # open-loop constant arrival rate: shows queueing when rate > capacity
  guidellm run --backend "$BACKEND" --tokenizer "$TOK" --data "$DATA" \
    --profile kind=constant,rate=50 \
    --constraint kind=max_duration,seconds=180 \
    --output kind=json,path=$OUT/rate50.json \
    --output kind=csv,path=$OUT/rate50.csv \
    --output kind=html,path=$OUT/rate50.html
}

run_sweep() {  # auto-finds min and max capacity, then steps between them
  guidellm run --backend "$BACKEND" --tokenizer "$TOK" --data "$DATA" \
    --profile kind=sweep \
    --constraint kind=max_duration,seconds=90 \
    --output kind=json,path=$OUT/sweep.json \
    --output kind=csv,path=$OUT/sweep.csv \
    --output kind=html,path=$OUT/sweep.html \
    --output kind=plot,path=$OUT/sweep.png
}

case "$STAGE" in
  ramp)  run_ramp ;;
  soak)  run_soak ;;
  rate)  run_rate ;;
  sweep) run_sweep ;;
  all)   run_ramp; run_soak; run_rate; run_sweep ;;
  *) echo "usage: $0 [all|ramp|soak|rate|sweep]"; exit 1 ;;
esac
echo ">> done. Results in ./$OUT  (open ${OUT}/*.html)"