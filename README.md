project hierarchy

my_model/                       # Root project folder
├── MANIFEST.in                 # Manifest file for package distribution
├── config/                    # Configuration files and parameters
│   ├── config.py              # Project-specific configuration variables (paths, constants)
│   └── __init__.py            # Makes 'config' a Python package
├── datasets/                  # Dataset files and any dataset-related utilities
│   ├── __init__.py            # Makes 'datasets' a Python package
│   ├── test_dataset.csv       # Test dataset CSV file
│   └── train_dataset.csv      # Training dataset CSV file
├── processing/                # Data processing and preprocessing code
│   ├── __init__.py            # Makes 'processing' a Python package
│   ├── data_handling.py       # Functions for data loading, saving, and general handling
│   └── preprocessing.py       # Data preprocessing (imputation, encoding, scaling, etc.)
├── trained_models/            # Folder to save/load serialized trained models
│   ├── classification.pkl     # Saved trained classification model file
│   └── __init__.py            # Makes 'trained_models' a Python package
├── __init__.py                # Makes 'my_model' a Python package (optional)
├── pipeline.py                # Pipeline combining preprocessing and model for training/prediction
├── training.py                # Model training script/module
├── evaluate.py                # Model evaluation and metrics reporting script/module
├── hyperparameter_tuning.py  # Hyperparameter tuning and model optimization code
├── VERSION                   # File specifying the project version
├── fast_api.py               # API server code to expose the model as a service
├── api_test.py               # create API requests to test the fast api post method
├── README.md                 # Project documentation and overview
├── requirements.txt          # List of Python dependencies
└── setup.py                  # Installation and packaging script for the project

tests/                        # Separate folder for test cases
├── pytest.ini                # Configuration file for pytest testing framework
└── test_prediction.py        # Unit tests for prediction functions/modules
