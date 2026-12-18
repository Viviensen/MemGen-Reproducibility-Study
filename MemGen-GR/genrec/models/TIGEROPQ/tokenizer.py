import fcntl
import json
import os

import numpy as np

from genrec.dataset import AbstractDataset
from genrec.models.TIGER.tokenizer import TIGERTokenizer
from genrec.utils import list_to_str


def opq_codes(sent_embs: np.ndarray, train_mask: np.ndarray, n_codebooks: int, codebook_size: int) -> np.ndarray:
    """
    Optimized product quantization (Ge et al., 2013) with Faiss: a learned rotation of the
    embedding, after which it is split into n_codebooks equal sub-vectors that are each
    quantized with their own codebook. Unlike residual quantization, the codes are not
    hierarchical: code j describes the j-th sub-vector, not a refinement of code j-1.

    The rotation also reduces the dimension to the largest multiple of n_codebooks
    (128 -> 126 for 3 codebooks), as product quantization needs equal sub-vectors.
    Trained on the items that occur in the training split, as TIGER's RQ.

    Returns an (n_items, n_codebooks) int array of codes in [0, codebook_size).
    """
    import faiss
    n_bits = int(np.log2(codebook_size))
    assert 2 ** n_bits == codebook_size, 'codebook size must be a power of 2'
    x = np.ascontiguousarray(sent_embs, dtype='float32')
    d = x.shape[1]
    d_out = (d // n_codebooks) * n_codebooks
    index = faiss.index_factory(d, f'OPQ{n_codebooks}_{d_out},PQ{n_codebooks}x{n_bits}')
    index.train(np.ascontiguousarray(x[train_mask]))
    opq = faiss.downcast_VectorTransform(faiss.downcast_index(index).chain.at(0))
    pq = faiss.downcast_index(faiss.downcast_index(index).index).pq
    packed = pq.compute_codes(opq.apply(x))
    codes = np.empty((x.shape[0], n_codebooks), dtype=np.int64)
    for i, row in enumerate(packed):
        reader = faiss.BitstringReader(faiss.swig_ptr(row), packed.shape[1])
        codes[i] = [reader.read(n_bits) for _ in range(n_codebooks)]
    return codes


class TIGEROPQTokenizer(TIGERTokenizer):
    """
    TIGER tokenizer with OPQ instead of RQ semantic IDs. Same sentence embeddings
    (sentence-t5-base + PCA 128, cached by the TIGER runs), same number of codebooks and
    codebook size, same conflict token, same token layout; only the quantizer differs.

    The IDs are written once per dataset to their own file (..._opq.sem_ids, next to TIGER's
    RQ file) under a file lock, so parallel runs on the same dataset share one set of IDs.
    """
    def __init__(self, config: dict, dataset: AbstractDataset):
        assert config.get('sid_quantizer', 'opq') == 'opq', 'TIGEROPQ only supports sid_quantizer: opq'
        assert config['rq_faiss'], 'TIGEROPQ uses Faiss (rq_faiss: True)'
        if 'sem_ids_path' not in config:
            sizes = [config['rq_codebook_size']] * (config['rq_n_codebooks'] + 1)
            config['sem_ids_path'] = os.path.join(
                dataset.cache_dir, 'processed',
                f'{os.path.basename(config["sent_emb_model"])}_{list_to_str(sizes, remove_blank=True)}_opq.sem_ids')
        super(TIGEROPQTokenizer, self).__init__(config, dataset)

    def _init_tokenizer(self, dataset: AbstractDataset):
        # Hold a lock while the IDs are created, so that runs starting at the same time
        # do not each build (or read a half-written) ID file.
        os.makedirs(os.path.dirname(self.sem_ids_path), exist_ok=True)
        with open(self.sem_ids_path + '.lock', 'w') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX)
            except OSError:
                self.log('[TOKENIZER] File locking not supported here; continuing without lock')
            return super(TIGEROPQTokenizer, self)._init_tokenizer(dataset)

    def _generate_semantic_id_faiss(self, sent_embs: np.ndarray, sem_ids_path: str, train_mask: np.ndarray) -> None:
        self.log(f'[TOKENIZER] Training OPQ with Faiss ({self.config["rq_n_codebooks"]} x '
                 f'{self.config["rq_codebook_size"]})...')
        codes = opq_codes(sent_embs, train_mask, self.config['rq_n_codebooks'], self.config['rq_codebook_size'])
        used = [len(np.unique(codes[:, j])) for j in range(codes.shape[1])]
        self.log(f'[TOKENIZER] OPQ codes used per codebook: {used}')
        item2sem_ids = self._extend_semantic_ids(codes)
        self.log(f'[TOKENIZER] Saving semantic IDs to {sem_ids_path}...')
        tmp = sem_ids_path + f'.tmp{os.getpid()}'
        with open(tmp, 'w') as f:
            json.dump(item2sem_ids, f)
        os.replace(tmp, sem_ids_path)   # atomic: readers never see a half-written file
