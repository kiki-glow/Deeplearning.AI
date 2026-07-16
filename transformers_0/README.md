# How to generate text: using different decoding methods for language generation with Transformers

Let's quickly install transformers and load the model. We will use GPT2 in PyTorch for demonstration, but the API is 1-to-1 the same for TensorFlow and JAX.

## Greedy Search

Greedy search is the simplest decoding method. It selects the word with the highest probability as its next word

Import the necessary classes from Transformers and PyTorch.
Detect whether a CUDA-capable GPU is available.
Load the GPT-2 tokenizer, which converts text to token IDs and back.
Load the pretrained GPT-2 language model, configure it to use the EOS token for padding, and move it to the selected device (GPU if available, otherwise CPU).