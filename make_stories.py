"""
Clean, high-quality TinyStories downloader.
Disables streaming to ensure perfect process termination on MacOS.
"""
import argparse
import re
import json
import gc
from pathlib import Path
from datasets import load_dataset

def clean_story(text):
    text = re.sub(r' +', ' ', text)
    return text.strip()

def make_pair(story):
    """(instruction, response) built from a story, or None if it is too short to split."""
    sentences = re.split(r'(?<=[.!?]) +', story)
    if len(sentences) <= 2:
        return None
    # The response must include the starting sentence so the model
    # learns to actually 'start' with what it was asked.
    return f"Write a story starting with: {sentences[0]}", story

def main():
    parser = argparse.ArgumentParser(description="Download TinyStories.")
    parser.add_argument("--output", type=str, default="data/stories.txt", help="Output file path")
    parser.add_argument("--num_docs", type=int, default=50000, help="Number of stories to download")
    args = parser.parse_args()

    print("🚀 Downloading TinyStories (Normal mode)...")
    # Disabling streaming=True removes the background threads that cause the hang.
    # This is the most stable way to handle data on MacOS.
    ds = load_dataset("roneneldan/TinyStories", split='train', streaming=False)
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    print(f"✍️ Writing to {args.output} and data/stories_instruct.jsonl...")
    
    with open(output_path, 'w', encoding='utf-8') as f_pre, \
         open("data/stories_instruct.jsonl", 'w', encoding='utf-8') as f_ins:
        
        # Accessing the dataset as a list/array is perfectly safe here.
        for i in range(min(args.num_docs, len(ds))):
            story = clean_story(ds[i]['text'])
            if len(story) < 150:
                continue
            
            f_pre.write(story + "\n\n")
            
            pair = make_pair(story)
            if pair:
                inst, resp = pair
                f_ins.write(json.dumps({"instruction": inst, "response": resp}) + "\n")
            
            count += 1
            if count % 5000 == 0:
                print(f"Progress: {count}/{args.num_docs} stories...")

    print(f"✅ Done! Final count: {count} stories.")
    
    # Explicitly clear dataset from memory before exiting
    del ds
    gc.collect()

if __name__ == "__main__":
    main()
