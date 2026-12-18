"""The two models added to the baseline (MemGen-GR/genrec/models/TIGERDec and TIGEROPQ).
Skipped when the training stack is not installed."""
import os

import numpy as np
import pytest
import yaml
from conftest import ROOT

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')
pytest.importorskip('sentence_transformers')   # imported by the baseline's TIGER tokenizer


@pytest.fixture
def dec_tokenizer():
    """TIGERDec tokenizer on five toy items with 4-token semantic IDs (no data, no ID generation)."""
    from genrec.models.TIGERDec.tokenizer import TIGERDecTokenizer
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'MemGen-GR', 'genrec', 'models', 'TIGERDec', 'config.yaml')))
    cfg.update(max_item_seq_len=3, num_beams=5)
    tok = TIGERDecTokenizer.__new__(TIGERDecTokenizer)
    tok.config, tok.user2id, tok.n_user_tokens = cfg, {'u': 1, 'v': 2}, 1
    tok.base_user_token, tok.eos_token = 1025, 1026
    tok.item2tokens = {'a': (1, 257, 513, 769), 'b': (2, 258, 514, 769), 'c': (3, 259, 515, 770),
                       'd': (4, 260, 516, 769), 'e': (5, 261, 517, 769)}
    return tok


SEQS = {'user': ['u', 'v'], 'item_seq': [['a', 'b', 'c', 'd'], ['e', 'a', 'b']]}


def test_decoder_only_sequence_layout(dec_tokenizer):
    tok = dec_tokenizer
    train = tok.tokenize_function(SEQS, 'train')
    test = tok.tokenize_function(SEQS, 'test')
    # train: one example per next item, context + target, loss only on the target
    assert len(train['input_ids']) == 3 + 2
    assert all(len(x) == tok.max_token_seq_len for x in train['input_ids'] + train['labels'])
    ids, labels = train['input_ids'][2], train['labels'][2]          # history a b c -> target d
    target = [4, 260, 516, 769, tok.eos_token]
    assert ids[-len(target):] == target and labels[-len(target):] == target
    assert set(labels[:-len(target)]) == {tok.ignored_label}
    assert ids[-len(target) - 1] == tok.sep_token
    # test: left-padded context ending in SEP, the target as label
    assert test['input_ids'][0][-1] == tok.sep_token
    assert test['labels'][0] == target
    assert len(test['input_ids'][0]) == tok.max_context_len


@pytest.mark.slow
def test_decoder_only_tiger_learns_and_beam_search_recovers_targets(dec_tokenizer):
    from genrec.models.TIGERDec.model import TIGERDec
    tok = dec_tokenizer
    torch.manual_seed(0)
    train = {k: torch.tensor(v) for k, v in tok.tokenize_function(SEQS, 'train').items()}
    test = tok.tokenize_function(SEQS, 'test')
    model = TIGERDec(tok.config, None, tok)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(300):
        opt.zero_grad()
        loss = model(train).loss
        loss.backward()
        opt.step()
    model.eval()
    out = model.generate({k: torch.tensor(v) for k, v in test.items()}, n_return_sequences=3, return_scores=True)
    assert out['preds'].shape == (2, 3, 4)
    for i in range(2):
        assert out['preds'][i, 0].tolist() == test['labels'][i][:4]


def test_opq_codes_cover_every_codebook():
    pytest.importorskip('faiss')
    from genrec.models.TIGEROPQ.tokenizer import opq_codes
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(3000, 32)).astype('float32')
    train = np.zeros(len(emb), bool)
    train[:2000] = True
    codes = opq_codes(emb, train, n_codebooks=3, codebook_size=16)
    assert codes.shape == (3000, 3) and codes.min() >= 0 and codes.max() < 16
    assert all(len(np.unique(codes[:, j])) > 8 for j in range(3))   # every codebook is used


def test_new_models_are_registered_in_the_baseline():
    from genrec.utils import get_config, get_model, get_tokenizer
    for name, tokenizer in [('TIGERDec', 'TIGERDecTokenizer'), ('TIGEROPQ', 'TIGEROPQTokenizer')]:
        assert get_model(name).__name__ == name
        assert get_tokenizer(name).__name__ == tokenizer
        cfg = get_config(name, 'AmazonReviews2014', None, {})
        assert cfg['model'] == name
