NORMALIZATION_METHODS = ["StandardScaler", "MinMaxScaler", "RobustScaler"]

TRAIN_TEST_RATIOS = {
    "60:40": 0.40,
    "70:30": 0.30,
    "80:20": 0.20,
}

N_REPETITIONS = 12
RANDOM_STATE_BASE = 1000
ALPHA = 0.05

SVM_CONFIG = {
    "kernel": "rbf",
    "C": 1.0,
    "gamma": "scale",
    "class_weight": None,
}
