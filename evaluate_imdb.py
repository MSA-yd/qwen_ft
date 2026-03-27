"""
Evaluate trained model on IMDB test set for sentiment classification accuracy.
"""
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Configuration
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "model", "Qwen2.5-1.5B")
LORA_PATH = "qwen2.5_1.5b_lora_results"
FULL_PATH = None
TEST_DATA = os.path.join(SCRIPT_DIR, "data/imdb_test.json")
MAX_SAMPLES = None  # Set to None to use all samples, or e.g. 1000 for quick test
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64  # Adjust based on GPU memory


def load_model():
    """Load the trained model (LoRA or full fine-tuned)."""
    print(f"Loading base model from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True, padding_side='left')
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    if base_model.config.pad_token_id is None:
        base_model.config.pad_token_id = tokenizer.eos_token_id
    
    # Check which model to load
    if LORA_PATH and LORA_PATH != "None":
        print(f"Loading LoRA adapter from {LORA_PATH}...")
        model = PeftModel.from_pretrained(base_model, LORA_PATH)
        model.eval()
        return tokenizer, model
    elif FULL_PATH and FULL_PATH != "None":
        print(f"Loading full fine-tuned model from {FULL_PATH}...")
        model = AutoModelForCausalLM.from_pretrained(
            FULL_PATH,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        model.eval()
        return tokenizer, model
    else:
        print("No trained model specified, using base model for evaluation.")
        base_model.eval()
        return tokenizer, base_model


def predict_sentiment_batch(tokenizer, model, texts, device):
    """Predict sentiment for a batch of reviews."""
    prompts = [
        f"Instruction: Is the following movie review positive or negative?\nInput: {text[:1024]}\nOutput:"
        for text in texts
    ]
    
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=pad_token_id
        )
    
    predictions = []
    for i, output in enumerate(outputs):
        response = tokenizer.decode(output, skip_special_tokens=True)
        
        if "Output:" in response:
            output_text = response.split("Output:")[-1].strip().lower()
        else:
            output_text = response.strip().lower()
        
        if "positive" in output_text and "negative" not in output_text:
            predictions.append(1)
        elif "negative" in output_text and "positive" not in output_text:
            predictions.append(0)
        elif "pos" in output_text[:10]:
            predictions.append(1)
        elif "neg" in output_text[:10]:
            predictions.append(0)
        else:
            predictions.append(-1)  # Unknown
    
    return predictions


def evaluate():
    """Evaluate model on test set."""
    print(f"Loading test data from {TEST_DATA}...")
    with open(TEST_DATA, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    
    if MAX_SAMPLES:
        test_data = test_data[:MAX_SAMPLES]
    
    print(f"Evaluating on {len(test_data)} samples with batch_size={BATCH_SIZE}...")
    
    tokenizer, model = load_model()
    
    correct = 0
    total = 0
    errors = 0
    results = []
    
    for i in tqdm(range(0, len(test_data), BATCH_SIZE), desc="Evaluating batches"):
        batch = test_data[i:i + BATCH_SIZE]
        texts = [item["input"] for item in batch]
        true_labels = [1 if item["output"].lower() == "positive" else 0 for item in batch]
        
        pred_labels = predict_sentiment_batch(tokenizer, model, texts, DEVICE)
        
        for pred, true in zip(pred_labels, true_labels):
            if pred == -1:
                errors += 1
                continue
            
            is_correct = pred == true
            if is_correct:
                correct += 1
            total += 1
            
            results.append({
                "true_label": true,
                "pred_label": pred,
                "correct": is_correct
            })
        
        if (i + BATCH_SIZE) % 1000 == 0:
            current_acc = correct / total if total > 0 else 0
            print(f"Progress: {min(i + BATCH_SIZE, len(test_data))}/{len(test_data)}, Current Accuracy: {current_acc:.4f}")
    
    # Calculate final accuracy
    accuracy = correct / total if total > 0 else 0
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Total samples evaluated: {total}")
    print(f"Parsing errors (skipped): {errors}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("="*50)
    
    # Save results
    results_path = "evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "errors": errors,
            "results": results[:100]  # Save first 100 for inspection
        }, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {results_path}")
    
    return accuracy


if __name__ == "__main__":
    evaluate()
