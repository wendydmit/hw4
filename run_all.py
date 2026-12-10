"""Run the whole pipeline: split the data, evaluate the models, analyze risk factors.

Usage:
    pip install -r requirements.txt
    python run_all.py
"""

import split_data
import evaluate
import risk_factors

if __name__ == "__main__":
    print("== 1/3 Split data ==")
    split_data.main()
    print("\n== 2/3 Evaluate models vs. baseline ==")
    evaluate.main()
    print("\n== 3/3 Risk factors ==")
    risk_factors.main()
