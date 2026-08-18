# GPU notebooks on Solomon — a short course

A hands-on introduction to running machine learning on **Solomon**, the GPU
machine in the Concordia University Wisconsin AI lab.

The worked example is a **QSAR pipeline**: predict a molecular property from
chemical structure using RDKit + Mordred descriptors, `RobustScaler`, random
forest, XGBoost, and a Keras neural network tuned with Hyperband.

No computer science background is assumed. Every cell is commented, and the
chemistry is the familiar part — the code is what we are teaching.

---

## Read this first: your workspace is temporary

This is the single most important thing to understand about Solomon, and the
thing most likely to lose someone's work.

When you open a project, it is **cloned fresh from GitHub**. When you press
**End**, the working copy is **deleted**.

| Button | What it does | Is your work safe? |
|---|---|---|
| **Save** (`Ctrl+S`) | Writes the file in the temporary workspace | No |
| **Commit** | Records a git snapshot, still only on Solomon | No |
| **Push** | Sends it to GitHub | **Yes** |
| **End** | Deletes the workspace | Unpushed work disappears |

**Push before you leave.** There is a 7-day recovery snapshot as a safety net,
but treat it as a fire extinguisher, not a filing cabinet.

Two other behaviours worth knowing:

- The notebook **auto-saves** about once a minute.
- It **shuts down after 2 hours idle**. A long-running calculation counts as
  activity, so training jobs are not killed out from under you.

## The other thing that confuses everyone

**`.py` files do not run with the Run button.**

Open a `.py` file in JupyterLab and you get a plain *text editor*. There is no
kernel attached, so pressing Run does nothing at all — no error, no output.
This is the most common "nothing happens" report.

Code executes in **`.ipynb` notebooks**. To run a `.py` file:

- open a Terminal (**File → New → Terminal**) and run `python yourfile.py`, or
- right-click the file → **Create Console for Editor**.

---

## The notebooks

Work through them in order — each one saves files the next one reads.

| # | Notebook | What it covers | GPU? |
|---|---|---|---|
| 00 | `00_start_here.ipynb` | Check the GPUs, verify the environment, prove the speed-up | Yes |
| 01 | `01_molecules_to_descriptors.ipynb` | SMILES → RDKit → Mordred descriptors → cleaning | No — CPU |
| 02 | `02_models_cpu_vs_gpu.ipynb` | `RobustScaler`, random forest, XGBoost CPU vs GPU | Partly |
| 03 | `03_keras_hyperband_gpu.ipynb` | Keras network + Hyperband search | **Yes** |
| 04 | `04_predict_new_molecules.ipynb` | Apply the saved model to new molecules | No |

### An honest word about the GPU

A GPU is not a general "make it faster" switch, and this course does not
pretend otherwise:

- **Descriptor generation (notebook 01) is CPU work.** The GPU sits idle. This
  is often the slowest step in a real QSAR project.
- **Random forest is CPU-only** in scikit-learn. No GPU option exists there.
- **XGBoost uses the GPU, but only wins by 2–3x here.** Solomon's CPU is a
  24-core Threadripper PRO with 48 threads, and XGBoost parallelises across
  them well. Notebook 02 measures this on both a small and a 200,000-row
  dataset rather than asserting a number.
- **Neural networks and hyper-parameter searches (notebook 03) are where the
  GPU earns its keep** — training dozens of candidate models is exactly the
  workload these cards are built for. Raw matrix arithmetic in notebook 00
  measures ~11x.

Knowing which of your steps is which will save more time than any tuning trick.

### Measured on Solomon

Numbers from an actual end-to-end run of these notebooks (900 molecules, 992
descriptors), so you know what to expect:

| Model | R² | Training time |
|---|---|---|
| Random forest (CPU) | 0.998 | 1.2 s |
| XGBoost (CPU) | 0.998 | 5.3 s |
| XGBoost (GPU) | 0.999 | 1.7 s |
| Neural net + Hyperband (GPU) | 0.982 | ~1.5 min search |

The target is a *computed* property, which is why the scores are so high — real
assay data is noisier and will not look like this.

---

## Environment

The course needs these packages. Two are worth calling out:

```
rdkit                 # molecule handling
mordredcommunity      # descriptors — NOT the dead `mordred` package
scikit-learn          # scaling, random forest, metrics
xgboost               # gradient boosting, GPU capable
keras                 # neural networks
keras-tuner           # Hyperband search
pandas pyarrow matplotlib joblib
```

### `mordred` vs `mordredcommunity`

The original `mordred` package was **last released in 2019** and breaks on
current Python and NumPy. `mordredcommunity` is the maintained fork.

It installs under a different name but imports identically, so no code changes:

```bash
pip install mordredcommunity      # NOT  pip install mordred
```
```python
from mordred import Calculator, descriptors    # unchanged
```

If a tutorial told you to `pip install mordred`, that is very likely the cause
of errors you have already hit.

### Keras runs on PyTorch here, not TensorFlow

Solomon already has PyTorch working against CUDA. Keras 3 can use PyTorch as
its engine, which avoids installing TensorFlow alongside it — the two ship
their own CUDA libraries and tend to conflict.

Every notebook that uses Keras sets this **before** importing it:

```python
import os
os.environ['KERAS_BACKEND'] = 'torch'   # must come before `import keras`
import keras
```

Keras reads that variable at import time; setting it afterwards does nothing.

---

## Notes for the instructor

**Install the stack once, system-wide.** These packages total a couple of
gigabytes. If ten trainees each `pip install` them into an ephemeral workspace,
that is ten downloads that vanish at the end of the session. Install them into
the shared JupyterLab environment instead, and everyone starts with a working
kernel.

**Run notebook 00 yourself before the session.** Its last cell prints exactly
which libraries are missing, which turns a room full of confusing import errors
into one clear checklist.

**Suggested pacing** — roughly two hours:

| Segment | Notebook | Time |
|---|---|---|
| Orientation, ephemeral workspaces, GPU check | 00 | 20 min |
| Molecules → descriptors | 01 | 30 min |
| Baseline models, the honest GPU comparison | 02 | 35 min |
| Hyperband on the GPU | 03 | 25 min |
| Predicting new molecules, applicability domain | 04 | 15 min |

Notebook 03's search cell takes a few minutes — a good moment to have everyone
open a Terminal and watch `watch -n1 nvidia-smi` while it runs.

**Point out the applicability-domain warning in notebook 04.** A model returns
a confident number for any input, including molecules nothing like its training
set. For a group coming from chemistry rather than statistics, this is the most
valuable idea in the course.

---

## Using your own data

Replace the dataset cell in notebook 01 with:

```python
df = pd.read_csv('data/my_measurements.csv')   # columns: smiles, <your target>
```

Everything downstream works unchanged — only the target column name needs
updating. The dataset the course ships with is **synthetic**: valid molecules
enumerated from fragments, with a *computed* property as the target, so the
notebooks run anywhere with no downloads and nothing is presented as
experimental data that is not.

## Regenerating the notebooks

The `.ipynb` files are build artifacts. Edit `tools/build_notebooks.py` and:

```bash
python3 tools/build_notebooks.py
```
