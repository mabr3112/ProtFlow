'''
This module contains all paths to tools integrated in ProtFlow. PRE_CMD are commands that should be run before the runner is executed (e.g. if import of a specific module is necessary for the environment to work)
'''
# path to root directory of ProtFlow:
PROTFLOW_DIR = "" # "/path/to/ProtFlow/"

# protflow environment python
PROTFLOW_ENV = "" # "/path/to/package_manager/envs/protflow/bin/"

# auxiliary runners directory path
#TODO: @Markus Implement checkup if AUXILIARY_RUNNER_SCRIPTS_DIR points to the correct directory (Think about pointing to protflow directory)!
AUXILIARY_RUNNER_SCRIPTS_DIR = "" # "/path/to/ProtFlow/protflow/tools/runners_auxiliary_scripts/"

# protein_generator.py
PROTEIN_GENERATOR_SCRIPT_PATH = ""

# ligandmpnn.py
LIGANDMPNN_SCRIPT_PATH = "" # "/path/to/LigandMPNN/run.py"
LIGANDMPNN_PYTHON_PATH = "" # "/path/to/anaconda3/envs/ligandmpnn_env/bin/python3"
LIGANDMPNN_PRE_CMD = "" # "echo 'this will be printed before running ligandmpnn'"

# PottsMPNN
POTTSMPNN_DIR = "" # "/path/to/PottsMPNN"
POTTSMPNN_PYTHON = "" # "/path/to/anaconda3/envs/PottsMPNN/bin/python"
POTTSMPNN_PRE_CMD = ""

# rosetta.py
ROSETTA_BIN_PATH = "" # "/path/to/Rosetta/main/source/bin/"
ROSETTA_PRE_CMD = ""

# attnpacker.py
ATTNPACKER_PYTHON_PATH = "" # "/path/to/anaconda3/envs/attnpacker/bin/python3"
ATTNPACKER_DIR_PATH = "" # "/path/to/AttnPacker/"
ATTNPACKER_PRE_CMD = ""


# rfdiffusion.py
RFDIFFUSION_SCRIPT_PATH = "" # "/path/to/RFdiffusion/scripts/run_inference.py"
RFDIFFUSION_PYTHON_PATH = "" # "/path/to/miniconda3/envs/SE3nv/bin/python"
RFDIFFUSION_PRE_CMD = ""

# rfdiffusion3.py
RFDIFFUSION3_SCRIPT_PATH = "" # "/path/to/miniconda3/envs/RFD3/bin/rfd3"
RFDIFFUSION3_PYTHON_PATH = "" # "/path/to/miniconda3/envs/RFD3/bin/python"
RFDIFFUSION3_PRE_CMD = ""


# esmfold.py
ESMFOLD_PYTHON_PATH = "" # "/path/to/miniconda3/envs/esm/bin/python"
ESMFOLD_PRE_CMD = ""

# af2
COLABFOLD_SCRIPT_PATH = "" # "/path/to/localcolabfold/colabfold-conda/bin/colabfold_batch"
COLABFOLD_PRE_CMD = ""

# fpocket
FPOCKET_PATH = "" # "/path/to/anaconda3/envs/protslurm/bin/fpocket"

# dssp
DSSP_PATH = "" # "/path/to/mambaforge/envs/dssp/bin/mkdssp"

# boltz
BOLTZ_PATH = "" # /path/to/CONDA/envs/boltz_env/bin/boltz
BOLTZ_PYTHON = "" # /path/to/conda/envs/boltz_env/bin/python
BOLTZ_PRE_CMD = ""

# Uplifting Boltz-2 kit (Boltz2Anthropic)
BOLTZ2_ANTHROPIC_PATH = "" # /path/to/uplifting-biomolecular-modeling/boltz2/run.sh or /path/to/env/bin/boltz2-opt
BOLTZ2_ANTHROPIC_PRE_CMD = "" # e.g. "source /path/to/kit-env/bin/activate && export BOLTZ_CACHE=/path/to/weights"

# gromacs
GROMACS_PATH = "" #/path/to/gromacs/bin/

# PLACER
PLACER_SCRIPT_PATH = "" # "/path/to/PLACER/run_PLACER.py"
PLACER_PYTHON_PATH = "" # "/path/to/mambaforge/envs/placer/bin/python"
PLACER_PRE_CMD = ""

# ESM
ESM_PYTHON_PATH = "" # "/path/to/package_manager/envs/your_esm_env/bin/python"
ESM_PRE_CMD = ""

# minifold
MINIFOLD_SCRIPT_PATH = "" # "/path/to/minifold/predict.py"
MINIFOLD_PYTHON_PATH = "" # "/path/to/mambaforge/envs/minifold/bin/python"
MINIFOLD_PRE_CMD = ""

# rfdiffusion3
RFDIFFUSION3_BIN_PATH = "" # "/path/to/mambaforge/envs/rfd3/bin/rfd3"
RFDIFFUSION3_MODEL_DIR = "" # "/path/to/foundry/models/rfd3/checkpoints/"
RFDIFFUSION3_PRE_CMD = ""

# rfd4_proteina
RFD4_PROTEINA_BIN_PATH = "" # "/path/to/RFD4-Proteina/.venv/bin/rfd4-generate"
RFD4_PROTEINA_DATA_PATH = "" # "/path/to/rfd4_data" -- exported as DATA_PATH; only needed for native (non-HuggingFace) checkpoints
RFD4_PROTEINA_PRE_CMD = "" # e.g. "source /path/to/RFD4-Proteina/.venv/bin/activate; export CLUSTER=local"

# protein generator
PROTEIN_GENERATOR_PYTHON_PATH = ""
PROTEIN_GENERATOR_SCRIPT_PATH = ""

# protenix
PROTENIX_BIN_PATH = "" # "/path/to/mambaforge/envs/protenix/bin/protenix"
PROTENIX_PRE_CMD = ""

# caliby
CALIBY_DIR_PATH = "" # "/path/to/caliby/"
CALIBY_PYTHON_PATH = "" # "/path/to/caliby/envs/caliby/bin/python"
CALIBY_PRE_CMD = "" # "source /path/to/caliby/env_setup.sh"

# frame2seq
FRAME2SEQ_PYTHON_PATH = "" # "/path/to/mambaforge/envs/frame2seq/bin/python3
FRAME2SEQ_PRE_CMD = ""


# sigmadock
SIGMADOCK_SCRIPT_PATH = "" # "/path/to/sigmadock/scripts/sample.py"
SIGMADOCK_PYTHON_PATH = "" # "/path/to/package_manager/envs/sigmadock/bin/python"
SIGMADOCK_CKPT_PATH = "" # "/path/to/sigmadock/model/sample_checkpoint_0.ckpt"
SIGMADOCK_PRE_CMD = "" # "export PATH=/path/to/package_manager/envs/sigmadock/bin:$PATH"

# hbplus
HBPLUS_PATH = "" # "/path/to/hbplus/hbplus"

# hydraprot
HYDRAPROT_DIR_PATH = "" #"/path/to/HydraProt"
HYDRAPROT_PYTHON_PATH = "" # "/path/to/miniconda3/envs/hydraprot/bin/python"

# mmseqs
MMSEQS_PATH = "" #/path/to/envs/mmseqs/bin/mmseqs"
MMSEQS_PRE_CMD = ""

# esmfold2
ESMFOLD2_PYTHON = "" # "/path/to/env/bin/python"
ESMFOLD2_PRE_CMD = ""

# localfold (colabfold-cuda: cf-af3, cf-af2, cf-ef2)
LOCALFOLD_DIR = "" # "/path/to/colabfold-cuda" (the checkout holding the built cf-* binaries)
LOCALFOLD_WEIGHTS_DIR = "" # optional, defaults to ~/.cache/localfold; set a shared path on a cluster
LOCALFOLD_PRE_CMD = ""
