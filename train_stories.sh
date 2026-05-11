#!/bin/bash
set -e

echo "=== TinyStories-Instruct Pipeline ==="
echo "Goal: A model that follows your instructions from scratch."
echo ""

# 1. Download Instructional Stories (Prompts + Stories)
echo "📥 Step 1/4: Downloading Instructional data..."
python3 make_stories.py --output data/stories.txt --num_docs 50000
echo ""

# 2. Train Tokenizer
echo "🔤 Step 2/4: Training tokenizer..."
python3 train_tokenizer.py \
    --data data/stories.txt \
    --vocab_size 2048 \
    --save_path checkpoints/tokenizer.json
echo ""

# 3. Pretrain (The foundation)
echo "🧠 Step 3/4: Pretraining (15000 steps)..."
python3 pretrain.py \
    --data data/stories.txt \
    --tokenizer checkpoints/tokenizer.json \
    --steps 15000 \
    --lr 4e-4 \
    --warmup 1000
echo ""

# 4. Fine-tuning (The "Assistant" behavior)
echo "📚 Step 4/4: Fine-tuning (5000 steps)..."
python3 finetune.py \
    --data data/stories_instruct.jsonl \
    --checkpoint checkpoints/ckpt_pretrain_final.pt \
    --tokenizer checkpoints/tokenizer.json \
    --steps 5000 \
    --lr 5e-5 \
    --warmup 1000
echo ""

echo "✅ Done! Now you have a real 'Story Assistant'."
echo "Test it with a real prompt:"
echo "  python3 generate.py --checkpoint checkpoints/ckpt_instruct_final.pt --prompt 'Write a story starting with: Once there was a red car.'"
