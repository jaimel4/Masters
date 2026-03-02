#!/bin/bash
# Multi-agent thesis pipeline — resumable
# Usage:
#   bash run_agents.sh          # Run all steps from the beginning
#   bash run_agents.sh 11       # Resume from step 11
cd ~/Desktop/Learning/stroke-decision-engine
source .venv/bin/activate

START=${1:-1}

run_step() {
    local step=$1
    local agent=$2
    local prompt=$3

    if [ "$step" -lt "$START" ]; then
        echo "--- Step $step: SKIPPED (starting from step $START) ---"
        return
    fi

    # Cooldown between steps to spread Bedrock quota usage
    if [ "$step" -gt "$START" ]; then
        echo "--- Cooling down 90s before step $step to avoid rate limits ---"
        sleep 90
    fi

    echo ""
    echo "--- Step $step: $agent ---"
    echo "always" | python -m agents.orchestrator ask "$agent" "$prompt"
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo ""
        echo "*** Step $step FAILED (exit code $rc). Resume with: bash run_agents.sh $step ***"
        exit $rc
    fi
}

echo "=== Phase 1: Research & Ideas ==="

run_step 1 ideas_agent "Read CLAUDE.md, PROGRESS.md, docs/ML_EXPERIMENT_LOG.md, and experiments/results/kaggle/model_comparison.json. We have ResNet-50 AUROC 0.973 on RSNA and 0.856 on CQ500. Classical ML fails on CQ500. Identify: (1) ML experiments to improve ICH results (other architectures, ensembles, augmentation, focal loss), (2) ischemic stroke dataset options and feasibility, (3) webapp features that add thesis value, (4) gaps an examiner would flag. Output prioritized task list."

run_step 2 researcher "Research publicly available ischemic stroke datasets suitable for ML classification. Consider ISLES 2022, ISLES 2015, ATLAS dataset. For each: what imaging modality (DWI, FLAIR, CT), number of cases, labels available, access method, and whether it can run on Kaggle or Colab. Also research what models work best for ischemic stroke detection. Write findings to a brief summary."

run_step 3 researcher "Research techniques to improve ICH detection AUROC, especially for cross-dataset generalization (our CQ500 AUROC is 0.856). Consider: EfficientNet-B4, DenseNet-121, vision transformers, ensemble methods, focal loss, MixUp augmentation, domain adaptation, test-time augmentation strategies beyond horizontal flip, and any published results on RSNA-to-CQ500 transfer. Summarize findings with expected AUROC improvements."

echo ""
echo "=== Phase 2: ML Experiments ==="

run_step 4 ml_engineer "Read docs/ML_EXPERIMENT_LOG.md and experiments/results/kaggle/model_comparison.json. Current best: ResNet-50 AUROC 0.973 RSNA, 0.856 CQ500. Improve results by: (1) implement EfficientNet-B4 and DenseNet-121 as alternative architectures in experiments/ml_training/models.py, (2) add focal loss option to training, (3) add MixUp augmentation, (4) create ensemble inference combining ResNet-50 + new models, (5) update the Kaggle notebook to support these. Target CQ500 AUROC above 0.89. Document everything in docs/ML_EXPERIMENT_LOG.md."

run_step 5 ml_engineer "Build an ischemic stroke detection pipeline. Read the researcher output above and CLAUDE.md for context. (1) Add ischemic stroke dataset loader to experiments/ml_training/datasets.py, (2) implement appropriate model architecture, (3) create training script, (4) ensure it works with synthetic data fallback for testing. The thesis needs to cover ischemic stroke ML not just hemorrhagic. Use the best publicly available dataset identified by the researcher."

echo ""
echo "=== Phase 3: Thesis Chapter Updates ==="

run_step 6 writer "Read docs/CHAPTER_4_IMPLEMENTATION.md and docs/ML_EXPERIMENT_LOG.md. Update Chapter 4 to include: (1) full-dataset RSNA training results, (2) CQ500 external validation methodology and pipeline, (3) any new model architectures added (EfficientNet, DenseNet, ensemble), (4) ischemic stroke pipeline if implemented. Keep academic tone, cite properly."

run_step 7 writer "Read docs/CHAPTER_5_EVALUATION.md and experiments/results/kaggle/model_comparison.json. Update Chapter 5 to include: (1) full RSNA results table (all models, per-subtype AUROC with CIs), (2) CQ500 external validation results table, (3) domain shift analysis (RSNA vs CQ500 AUROC drop), (4) classical ML failure analysis on CQ500, (5) patient-level vs slice-level evaluation. Add proper statistical reporting."

run_step 8 writer "Read docs/CHAPTER_6_DISCUSSION.md. Update to discuss: (1) domain shift implications - 0.117 AUROC drop from RSNA to CQ500, what this means for SA deployment, (2) why classical ML features fail to generalize, (3) comparison with published literature (Chilamkurthy 0.94 on CQ500 vs our 0.856), (4) limitations and future work including ischemic stroke coverage."

run_step 9 writer "Read docs/CHAPTER_7_CONCLUSION.md. Update with final results: ResNet-50 0.973 RSNA, 0.856 CQ500. Summarize key contributions and findings including external validation results."

echo ""
echo "=== Phase 4: Quality Pipeline ==="

run_step 10 de_ai_editor "Read and de-AI edit docs/CHAPTER_4_IMPLEMENTATION.md, docs/CHAPTER_5_EVALUATION.md, docs/CHAPTER_6_DISCUSSION.md, and docs/CHAPTER_7_CONCLUSION.md. Remove AI-sounding patterns, make language natural and academic."

run_step 11 reference_auditor "Audit all citations in docs/CHAPTER_4_IMPLEMENTATION.md, docs/CHAPTER_5_EVALUATION.md, docs/CHAPTER_6_DISCUSSION.md, and docs/CHAPTER_7_CONCLUSION.md. Check that every citation has a matching BibTeX entry in thesis/references.bib. Flag any missing or fabricated references."

run_step 12 reviewer "Review the updated docs/CHAPTER_4_IMPLEMENTATION.md, docs/CHAPTER_5_EVALUATION.md, docs/CHAPTER_6_DISCUSSION.md, and docs/CHAPTER_7_CONCLUSION.md. Check for: consistency with ML results in model_comparison.json, proper statistical reporting, examiner-ready quality, logical flow. List any issues."

echo ""
echo "=== ALL DONE ==="
echo "Check git status for changes made by agents."
