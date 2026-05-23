import sys
import os

from database import run_pipeline
from models import run_model

def main():
    print("=" * 60)
    print("  CANADIAN HOUSING - MILESTONE 2 PIPELINE")
    print("=" * 60)
    
    cleaned = run_pipeline()
    models, results_df = run_model(cleaned)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)

    # print(results_df['date'].unique())

    return cleaned, models, results_df

if __name__ == "__main__":
    cleaned, models, results_df = main()