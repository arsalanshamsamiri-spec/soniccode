# SONIC-EEG Code

| Folder | Tools |
|---|---|
| `python/sonic-eeg/` | k-wave-python, MNE-Python, NumPy, SciPy, nibabel |
| `python/sonic-eeg/echo_lab/` | PyTorch, scikit-learn, k-wave-python |
| `python/sonic-eeg/ablate/` | k-wave-python, pytest |
| `python/sonic-eeg/validation/` | k-wave-python, MNE-Python |
| `python/therapy-extensions/` | k-wave-python, scikit-learn |
| `python/retunify/` | pandas, SciPy, MNE-Python |
| `cadquery-helmet/` | CadQuery |

Files by tool: [TOOLS.md](TOOLS.md). Related: [RETUNIFY2](https://github.com/arsalanshamsamiri-spec/RETUNIFY2) (Node.js).

```bash
pip install -r requirements.txt
cd python/sonic-eeg && python 01_eeg_dipole.py
```
