"""
INGRES Groundwater Prediction — Convenience Training Entrypoint.

Run this script from the project root to train all models and save results:

    python train.py [--data-path PATH] [--output-dir DIR]

The trained Random Forest model is saved to results/groundwater_random_forest.pkl.
"""
from src.model import main

if __name__ == "__main__":
    main()
