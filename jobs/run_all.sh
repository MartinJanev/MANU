#!/bin/bash
# Login node: submit one stage of the paper's runs.
#   One array job per line below (sbatch --array=...%1): its models run one after another.
#   bash jobs/run_all.sh dev      short test of every model and task on the dev patients (replaces older dev results)
#   bash jobs/run_all.sh main     every model on the split paper, then MS FLAIR
#   bash jobs/run_all.sh second   Q&A and prior knowledge for the six full-prompt models
#   DRY_RUN=1 bash jobs/run_all.sh <stage>     print the sbatch commands only
# main and second resume: submitting again runs only what is missing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

STAGE=${1:-}
case "$STAGE" in
    dev|main|second) ;;
    *) echo "Usage: bash jobs/run_all.sh dev|main|second" >&2; exit 1 ;;
esac

# fast first, so a short night still finishes most models
FULL_PROMPT="qwen3vl8b lingshu7b qoqmed7b healthgptpro27b fleming8b medgemma15"
MODELS="hlip m3dlamed_phi3 m3dlamed_llama2 radfm_qna med2e3 braingemma3d $FULL_PROMPT"

if [ "${DRY_RUN:-0}" != 1 ] && ! grep -q "SETUP FINISHED: ok" results/slurm/setup_paper.log 2>/dev/null; then
    echo "STOP: the downloads of Block 1 have not finished OK. Send Claude the output of:" >&2
    echo "  tail -5 results/slurm/setup_paper.log" >&2
    exit 1
fi

submit() {  # job name, model folders (space-separated), runner arguments: one array job, one model at a time
    local name=$1 models
    read -ra models <<< "$2"
    shift 2
    local cmd=(sbatch --array=0-$((${#models[@]} - 1))%1 -J "$name" jobs/run_model.sh "$(IFS=,; echo "${models[*]}")" "$@")
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "${cmd[*]}"
    else
        "${cmd[@]}"
    fi
}

case "$STAGE" in
dev)
    submit radfm_demo radfm_qna --demo
    submit dev "$MODELS" --split dev --controls --fresh
    submit dev_qna "$FULL_PROMPT" --split dev --controls --fresh --task qna
    submit dev_prior "$FULL_PROMPT" --split dev --controls --fresh --task prior --datasets molab,ms
    ;;
main)
    submit paper "$MODELS" --split paper --controls
    submit paper_flair "$MODELS" --split paper --controls --datasets ms --ms-flair
    ;;
second)
    submit paper_qna "$FULL_PROMPT" --split paper --controls --task qna
    submit paper_prior "$FULL_PROMPT" --split paper --controls --task prior --datasets molab,ms
    ;;
esac
