from pathlib import Path

MAX_E_DEPTH    = 25.0
MIN_E_DEPTH    = 0.1
TREE_WIDTH     = 64 # files per leaf
TREE_DEPTH     = 4  # directory levels
SHARD_SIZE     = 64
MAX_COMPONENTS = 3

PROCESSED_HEIGHT = 768
PROCESSED_WIDTH  = 1024

hypersim_name   = "hypersim"
ibims_name      = "iBims-1"
nyuv2_name      = "NYU-Depth-V2"
wmg_indoor_name = "WMGStereo-Indoor"
diode_name      = "DIODE-Indoor" # Raw name is just "DIODE" but we name the formatted version "DIODE-Indoor" because it's only indoor samples.


# Configure dataset paths below for your local setup.

standardize_paths = { # file formatting, filtering and conversion, used for train/val splits
    hypersim_name : {
        "raw"     : Path("/path/to/hypersim/raw"),
        "std"     : Path("/path/to/hypersim/std"),
        "std_viz" : Path("/path/to/hypersim/std_viz"),
    },
}

format_paths = { # only file formatting, no modification of the data, used in zero-shot benchmarks
    ibims_name : {
        "raw"     : Path("/path/to/ibims/raw"),
        "fmt"     : Path("/path/to/ibims/fmt"),
        "fmt_viz" : Path("/path/to/ibims/fmt_viz"),
    },
    nyuv2_name : {
        "raw"     : Path("/path/to/nyuv2/raw"),
        "fmt"     : Path("/path/to/nyuv2/fmt"),
        "fmt_viz" : Path("/path/to/nyuv2/fmt_viz"),
    },
    diode_name : {
        "raw"     : Path("/path/to/diode/raw"),
        "fmt"     : Path("/path/to/diode_indoor/fmt"),
        "fmt_viz" : Path("/path/to/diode_indoor/fmt_viz"),
    },
    wmg_indoor_name : {
        "raw"     : Path("/path/to/wmgstereo_indoor/raw"),
        "fmt"     : Path("/path/to/wmgstereo_indoor/fmt"),
        "fmt_viz" : Path("/path/to/wmgstereo_indoor/fmt_viz"),
    },
}

processed_paths = {
    hypersim_name : {
        "train" : Path("/path/to/hypersim/processed/train"),
        "val"   : Path("/path/to/hypersim/processed/val"),
        "test"  : Path("/path/to/hypersim/processed/test"),
    },
    "mixed" : {
        "train" : Path("/path/to/mixed/processed/train"),
    }
}

SPLITS_TO_MIX_PATHS = [
    processed_paths[hypersim_name]["train"],
    processed_paths[hypersim_name]["val"],
]