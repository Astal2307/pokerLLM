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


def downloadModel(model_name, base_path):
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=model_name,
        local_dir=base_path / "cache" / "huggingface" / model_name[model_name.rfind("/") + 1 :]
    )

    print(f"Model {model_name} downloaded to {base_path / 'cache' / 'huggingface' / model_name[model_name.rfind('/') + 1 :]}")
    

def main():
    pass

if __name__ == "__main__":
    main()