# MedVision AI
Educational chest X-ray analysis prototype using TorchXRayVision's NIH DenseNet121 checkpoint. No model training is performed by this application.

## Run in the existing WSL environment
Extract these files into ~/MedVision-AI (keep existing sample images and scripts).

```
cd ~/MedVision-AI
conda activate medvision
python -m streamlit run app.py --server.address 127.0.0.1
```
Open http://localhost:8501 in Windows. The model uses the existing TorchXRayVision cache. If dependencies are missing, install them in your existing medvision environment; CPU PyTorch is sufficient.

## Design
DenseNet121 is the neural perception tool. The knowledge-based, goal-based agent in `medvision/reasoning.py` stores grounded facts, fires seven propositional workflow rules until a fixpoint, selects actions, observes their outcomes and repeats inference. No A*, first-order logic, automated planning or clinical diagnostic reasoning is claimed. The 0.50 checkpoint operating point is preserved; 0.60 and a count of three borderline findings are unvalidated experimental workflow policies. Grad-CAM is requested for higher-score-band findings, with at most three attempts in descending score order. All actions and rule effects are recorded in the reasoning trace. Invalid or unconfirmed inputs request a new image; no higher-score-band findings cause abstention. Neither abstention nor a below-threshold score means a normal radiograph. The UI and report share the reasoning result; clinical metadata is not used for inference.

## Test and run
```
python -m tests.test_reasoning
python -m streamlit run app.py --server.address 127.0.0.1
```

## Demo checklist
1. Upload each of the three original sample images separately and confirm each is an authorized, de-identified frontal radiograph.
2. Compare all 14 scores with `predict.py`. Inspect the trace, Grad-CAM requests and outcomes, and two-page PDF. Confirm UI/PDF use identical tiers.
3. Try an unsupported file, a corrupt JPEG/PNG, and a valid non-X-ray image without confirming it. A valid ordinary photograph cannot be automatically identified by this app; user confirmation is not medical image validation.
4. Re-upload another image: previous scores, heatmaps, and PDF should disappear before analysis.
5. Cite TorchXRayVision and the NIH dataset; do not claim original training or medical validation.

Model source: https://github.com/mlmed/torchxrayvision
Documentation: https://mlmed.org/torchxrayvision/models.html
Use de-identified, authorized sample frontal radiographs only. This software does not verify that an upload is a chest radiograph or establish its clinical quality. No clinical decisions should be based on its output.
