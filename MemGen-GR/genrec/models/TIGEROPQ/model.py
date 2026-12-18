from genrec.models.TIGER.model import TIGER


class TIGEROPQ(TIGER):
    """TIGER with OPQ semantic IDs. The model is unchanged; only the tokenizer
    (TIGEROPQTokenizer) builds the semantic IDs differently."""
