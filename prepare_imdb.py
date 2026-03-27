"""
Download IMDB dataset and convert to Alpaca format for SFT training.
"""
import json
from datasets import load_dataset
from sklearn.model_selection import train_test_split

def main():
    print("Loading IMDB dataset...")
    imdb = load_dataset("imdb", split="train")
    
    print(f"Total samples: {len(imdb)}")
    
    # Convert to Alpaca format
    alpaca_data = []
    for i, item in enumerate(imdb):
        label_text = "positive" if item["label"] == 1 else "negative"
        alpaca_item = {
            "instruction": f"Is the following movie review positive or negative? Classify the sentiment.",
            "input": item["text"][:1024] if len(item["text"]) > 1024 else item["text"],  # Truncate long reviews
            "output": label_text
        }
        alpaca_data.append(alpaca_item)
        
        if (i + 1) % 5000 == 0:
            print(f"Processed {i + 1} samples...")
    
    # Split into train and validation sets (90% train, 10% val)
    train_data, val_data = train_test_split(alpaca_data, test_size=0.1, random_state=42)
    
    print(f"Train samples: {len(train_data)}, Val samples: {len(val_data)}")
    
    # Save train set
    train_output_path = "data/imdb_train.json"
    with open(train_output_path, "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(train_data)} samples to {train_output_path}")
    
    # Save validation set
    val_output_path = "data/imdb_val.json"
    with open(val_output_path, "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(val_data)} samples to {val_output_path}")
    
    # Load test set
    imdb_test = load_dataset("imdb", split="test")
    print(f"Test samples: {len(imdb_test)}")
    
    # Convert test to Alpaca format
    test_data = []
    for item in imdb_test:
        label_text = "positive" if item["label"] == 1 else "negative"
        alpaca_item = {
            "instruction": "Is the following movie review positive or negative? Classify the sentiment.",
            "input": item["text"][:1024] if len(item["text"]) > 1024 else item["text"],
            "output": label_text
        }
        test_data.append(alpaca_item)
    
    # Save test set
    test_output_path = "data/imdb_test.json"
    with open(test_output_path, "w", encoding="utf-8") as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(test_data)} samples to {test_output_path}")
    
    # Update dataset_info.json
    dataset_info_path = "data/dataset_info.json"
    with open(dataset_info_path, "r") as f:
        dataset_info = json.load(f)
    
    dataset_info["imdb_train"] = {
        "file_name": "imdb_train.json"
    }
    dataset_info["imdb_val"] = {
        "file_name": "imdb_val.json"
    }
    dataset_info["imdb_test"] = {
        "file_name": "imdb_test.json"
    }
    
    with open(dataset_info_path, "w") as f:
        json.dump(dataset_info, f, indent=2)
    
    print("Updated dataset_info.json")
    print("Dataset split complete: imdb_train (90%), imdb_val (10%), imdb_test (25,000)")

if __name__ == "__main__":
    main()
