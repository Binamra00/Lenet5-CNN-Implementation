from train import main as train_main
from test import main as test_main

if __name__ == "__main__":
    print("[PIPELINE] Starting full pipeline: training + analysis")
    train_main()
    test_main()
    print("[PIPELINE] Full pipeline complete. All outputs are in the 'outputs/' folder.")
