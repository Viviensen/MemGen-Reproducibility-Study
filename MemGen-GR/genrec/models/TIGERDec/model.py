import torch
from transformers import GPT2Config, GPT2LMHeadModel

from genrec.dataset import AbstractDataset
from genrec.model import AbstractModel
from genrec.tokenizer import AbstractTokenizer


class TIGERDec(AbstractModel):
    """
    Decoder-only variant of TIGER (Rajput et al., NeurIPS 2023): the same semantic-ID
    generative retrieval, but the history and the generated semantic ID share one causal
    GPT-2 sequence instead of going through a T5 encoder and decoder. See
    TIGERDecTokenizer for the sequence layout.
    """
    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super(TIGERDec, self).__init__(config, dataset, tokenizer)
        gpt2config = GPT2Config(
            vocab_size=tokenizer.vocab_size,
            n_positions=tokenizer.max_token_seq_len,
            n_embd=config['n_embd'],
            n_layer=config['n_layer'],
            n_head=config['n_head'],
            n_inner=config['n_inner'],
            activation_function=config['activation_function'],
            resid_pdrop=config['resid_pdrop'],
            embd_pdrop=config['embd_pdrop'],
            attn_pdrop=config['attn_pdrop'],
            layer_norm_epsilon=config['layer_norm_epsilon'],
            initializer_range=config['initializer_range'],
            bos_token_id=tokenizer.sep_token,
            eos_token_id=tokenizer.eos_token,
            pad_token_id=tokenizer.padding_token,
        )
        self.gpt2 = GPT2LMHeadModel(gpt2config)

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(p.numel() for p in self.gpt2.get_input_embeddings().parameters() if p.requires_grad)
        return f'#Embedding parameters: {emb_params}\n' \
               f'#Non-embedding parameters: {total_params - emb_params}\n' \
               f'#Total trainable parameters: {total_params}\n'

    @staticmethod
    def _position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
        # Left padding: positions count from the first real token (as generate() does).
        pos = attention_mask.long().cumsum(-1) - 1
        return pos.masked_fill(attention_mask == 0, 1)

    def forward(self, batch: dict):
        """Returns the GPT-2 output; .loss is the mean cross-entropy over the target
        tokens (labels != -100), shifted inside GPT2LMHeadModel."""
        return self.gpt2(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            position_ids=self._position_ids(batch['attention_mask']),
            labels=batch['labels'],
        )

    def generate(self, batch: dict, n_return_sequences: int = 1, return_scores: bool = False):
        """Beam search after SEP, as TIGER.generate: returns (batch, n_return_sequences, n_digit)
        semantic-ID tokens, and the beam scores if return_scores."""
        n_digit = self.tokenizer.n_digit
        input_ids = batch['input_ids']
        batch_size, context_len = input_ids.shape
        with torch.no_grad():
            outputs = self.gpt2.generate(
                input_ids=input_ids,
                attention_mask=batch['attention_mask'],
                max_new_tokens=n_digit + 1,
                num_beams=self.config['num_beams'],
                num_return_sequences=n_return_sequences,
                return_dict_in_generate=True,
                output_scores=True,
                use_cache=True,
                pad_token_id=self.tokenizer.padding_token,
                eos_token_id=self.tokenizer.eos_token,
            )
        sequences = outputs.sequences[:, context_len:context_len + n_digit]
        if sequences.shape[1] < n_digit:   # every beam stopped early: pad (counted as illegal)
            pad = sequences.new_full((sequences.shape[0], n_digit - sequences.shape[1]), self.tokenizer.padding_token)
            sequences = torch.cat([sequences, pad], dim=1)
        pred_tokens = sequences.reshape(batch_size, n_return_sequences, n_digit)
        if return_scores:
            return {'preds': pred_tokens,
                    'scores': outputs.sequences_scores.reshape(batch_size, n_return_sequences)}
        return pred_tokens
