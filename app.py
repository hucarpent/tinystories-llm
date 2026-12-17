"""A local web page for trying the model. Uses weights/ if it is there, and downloads the weights if not."""

from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import snapshot_download

from generate import load_model_and_tokenizer
from tokenizer import Tokenizer

MAX_NEW_TOKENS = 400

folder = "weights"
if not Path(folder).exists():
    folder = snapshot_download("hucarpent/tinystories-llm", allow_patterns=["*.safetensors", "*.json"])
model, tok = load_model_and_tokenizer(folder, "cpu")  # fast enough: about a second per story on an M2


def write_story(opening: str, temperature: float) -> str:
    opening = " ".join(opening.split())[:200]
    if not opening:
        raise gr.Error("Type an opening sentence first.")
    if opening[-1] not in ".!?":
        opening += "."  # every training prompt ended like this
    prompt = tok.encode(f" Write a story starting with: {opening}")
    ids = [tok.special[Tokenizer.INSTRUCTION], *prompt, tok.special[Tokenizer.RESPONSE]]
    out = model.generate(torch.tensor([ids]), MAX_NEW_TOKENS, temperature, 40, tok.special[Tokenizer.EOS])
    story = tok.decode(out[0].tolist()).strip()
    return story if out.size(1) < MAX_NEW_TOKENS else story + " […]"


with gr.Blocks(title="tinystories-llm") as demo:
    gr.Markdown(
        "# tinystories-llm\n"
        "A 34.6-million-parameter language model, written from scratch in PyTorch and trained on an 8 GB MacBook. "
        "Give it an opening sentence and it writes a short children's story.\n\n"
        "It only knows the simple words of stories for small children, and the plot often wanders. "
        "[Code](https://github.com/hucarpent/tinystories-llm) · "
        "[Weights and results](https://huggingface.co/hucarpent/tinystories-llm)"
    )
    opening = gr.Textbox(label="Opening sentence", value="Once there was a lazy dragon.", max_length=200)
    temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.1, label="Temperature (higher is more surprising)")
    button = gr.Button("Write a story", variant="primary")
    story = gr.Textbox(label="Story", lines=12)
    gr.Examples(
        [
            ["Once there was a beautiful fairy."],
            ["One day, a little boy named Tim went to the park with his mom."],
            ["Once upon a time, there was a little rabbit who was afraid of the dark."],
        ],
        inputs=opening,
    )
    gr.on([button.click, opening.submit], write_story, [opening, temperature], story)

if __name__ == "__main__":
    demo.launch()
