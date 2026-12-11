# Run in Google Colab

1. Open a blank notebook at https://colab.research.google.com/.
2. Run:

```python
!git clone https://github.com/Vaibhav-sa30/mech-interp-experiments.git
%cd mech-interp-experiments
!pip install -r requirements.txt
```

3. Select **Runtime → Change runtime type → T4 GPU** if available. GPT-2 Small can also be tested on CPU with a smaller batch.
4. Restart the runtime if installation requests it.
5. Verify the environment:

```python
import torch
import transformer_lens
print("Torch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("TransformerLens:", transformer_lens.__version__)
```

6. Load GPT-2 Small and run baseline checks before launching a full head-ablation sweep.

## Saving work

Mount Google Drive for persistent outputs, or download the completed notebook before closing the runtime. Commit the notebook and small CSV/PNG outputs to this repository. Do not upload model weights, API keys, or large activation caches.
