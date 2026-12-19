from nltk.translate.bleu_score import sentence_bleu
import warnings

warnings.filterwarnings("ignore")

candidate = ["it", "is", "a", "nice", "day", "today"]
reference = [["today", "is", "a", "nice", "day"]]
print(
    "1_gram-->",
    sentence_bleu(references=reference, hypothesis=candidate, weights=(1, 0, 0, 0)),
)
print(
    "2_gram-->",
    sentence_bleu(references=reference, hypothesis=candidate, weights=(0.5, 0.5, 0, 0)),
)
print(
    "3_gram-->",
    sentence_bleu(
        references=reference, hypothesis=candidate, weights=(0.33, 0.33, 0.33, 0)
    ),
)
print(
    "4_gram-->",
    sentence_bleu(
        references=reference, hypothesis=candidate, weights=(0.25, 0.25, 0.25, 0.25)
    ),
)
