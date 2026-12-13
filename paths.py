from pathlib import Path


# DIRECTORIO PRINCIPAL
ALIS_DIR = Path(__file__).resolve().parent

SLR_DIR = ALIS_DIR / "slr"
WEB_DIR = ALIS_DIR / "web"

# STATIC MLP
MLP_DATASET_DIR = SLR_DIR / "dataset" / "static_signs"
MLP_REPORTS_DIR = SLR_DIR / "reports" / "static_signs"
MLP_SPLITS_DIR = MLP_DATASET_DIR / "splits_loso"
MLP_MODEL_DIR = SLR_DIR / "models" / "static_signs"

# DYNAMIC LSTM
LSTM_DATASET_DIR = SLR_DIR / "dataset" / "dynamic_signs"
LSTM_REPORTS_DIR = SLR_DIR / "reports" / "dynamic_signs"
LSTM_SPLITS_DIR = LSTM_DATASET_DIR / "splits"
LSTM_MODEL_DIR = SLR_DIR / "models" / "dynamic_signs"