from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

torch_device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained("gpt2")

# add the EOS token as PAD token to avoid warnings
model = AutoModelForCausalLM.from_pretrained("gpt2", pad_token_id=tokenizer.eos_token_id).to(torch_device)
# AutoModelForCausalLM - creates a language model suitable for text generation. "Casual" means the model predicts the next token based only on previous tokens
# .from_pretrained("gpt2") - loads the pretrained GPT-2 weights
# .to(torch_device) - moves the model onto the selected hardware. without this step, the model would remain on the CPU by default.