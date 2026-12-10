def createDirStructure(base_path):
    """
    MyDrive/pokerLLM/
    ├── cache/
    │   └── huggingface/
    ├── datasets/
    ├── checkpoints/
    ├── runs/
    └── exports/
    """
    (base_path / "cache" / "huggingface").mkdir(parents=True, exist_ok=True)
    (base_path / "datasets").mkdir(parents=True, exist_ok=True)
    (base_path / "checkpoints").mkdir(parents=True, exist_ok=True)
    (base_path / "runs").mkdir(parents=True, exist_ok=True)
    (base_path / "exports").mkdir(parents=True, exist_ok=True)

    print(f"Drive directory structure created")

def main():
    pass

if __name__ == "__main__":
    main()