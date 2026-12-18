from transformers import T5ForConditionalGeneration, T5Config

config = T5Config.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("t5-small")

num_encoder_layers = config.num_layers
num_decoder_layers = config.num_decoder_layers
d_model = config.d_model
vocab_size = config.vocab_size
num_params = sum(p.numel() for p in model.parameters())

print(f"Encoder layers: {num_encoder_layers}")
print(f"Decoder layers: {num_decoder_layers}")
print(f"Hidden dim: {d_model}")
print(f"Vocab size: {vocab_size}")
print(f"Total parameters: {num_params:,}")
