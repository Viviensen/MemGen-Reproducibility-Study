from genrec.models.TIGER.tokenizer import TIGERTokenizer


class TIGERDecTokenizer(TIGERTokenizer):
    """
    Tokenizer for decoder-only TIGER. Same semantic IDs, user token and history window
    as TIGERTokenizer; only the layout of an example changes, because the context and
    the target now share one causal sequence:

        [pad ... pad] user  item_1 ... item_n  SEP  t_1 ... t_d  EOS
        '----------------- context ---------------' '--- target ---'

    The context is the TIGER encoder input with its EOS replaced by a separate SEP token
    (so that SEP means "generate the next item" and EOS keeps meaning "end of item").
    Sequences are left-padded so that generation continues right after SEP.

      train:     input_ids = context + target, labels = -100 except on the target
                 (the loss covers exactly the tokens T5's decoder is trained on)
      val/test:  input_ids = context only, labels = target (as TIGER, for the evaluator)
    """
    ignored_label = -100

    @property
    def sep_token(self) -> int:
        return self.eos_token + 1

    @property
    def vocab_size(self) -> int:
        return self.eos_token + 2

    @property
    def max_context_len(self) -> int:
        # user token + item tokens + SEP (same length as TIGER's encoder input)
        return self.config['max_item_seq_len'] * self.n_digit + 2

    @property
    def max_token_seq_len(self) -> int:
        return self.max_context_len + self.n_digit + 1

    def _context(self, example: dict) -> list:
        ids = [self._token_single_user(example['user'])]
        for item in example['item_seq'][:-1][-self.config['max_item_seq_len']:]:
            ids.extend(self._token_single_item(item))
        ids.append(self.sep_token)
        return ids

    def _tokenize_once(self, example: dict, split: str = 'test') -> tuple:
        context = self._context(example)
        target = list(self._token_single_item(example['item_seq'][-1])) + [self.eos_token]
        if split == 'train':
            ids = context + target
            labels = [self.ignored_label] * len(context) + target
            length = self.max_token_seq_len
        else:
            ids, labels, length = context, target, self.max_context_len
        n_pad = length - len(ids)
        input_ids = [self.padding_token] * n_pad + ids
        attention_mask = [0] * n_pad + [1] * len(ids)
        if split == 'train':
            labels = [self.ignored_label] * n_pad + labels
        return input_ids, attention_mask, labels

    def tokenize_function(self, examples: dict, split: str) -> dict:
        all_input_ids, all_attention_mask, all_labels = [], [], []
        for user, item_seq in zip(examples['user'], examples['item_seq']):
            if split == 'train':   # one example per next item, as TIGER
                cur = [{'user': user, 'item_seq': item_seq[:j + 2]} for j in range(len(item_seq) - 1)]
            else:
                cur = [{'user': user, 'item_seq': item_seq}]
            for ex in cur:
                input_ids, attention_mask, labels = self._tokenize_once(ex, split)
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
        return {'input_ids': all_input_ids, 'attention_mask': all_attention_mask, 'labels': all_labels}
