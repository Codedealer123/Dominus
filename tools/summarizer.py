import math
import re

from sumy.nlp.stemmers import Stemmer
from sumy.nlp.tokenizers import Tokenizer
from sumy.parsers.plaintext import PlaintextParser
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.utils import get_stop_words


def recommend_sentence_count(text: str, detail_level: str = "balanced") -> int:
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)

    if word_count == 0:
        return 0

    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()
    ]

    sentence_count = len(sentences)

    ratios = {"gist": 0.20, "balanced": 0.40, "detailed": 0.55}

    ratio = ratios.get(detail_level.lower(), 0.25)

    recommended = math.ceil(sentence_count * ratio)

    if sentence_count >= 3:
        recommended = max(2, recommended)

    return min(recommended, sentence_count)


def summarizer(text: str, prompt: str, detail_level="balanced"):
    if not text.strip():
        return "No text provided."

    parser = PlaintextParser.from_string(text, Tokenizer("english"))

    document = parser.document

    if not document.sentences:
        return "Could not detect any sentences."

    sentences_count = recommend_sentence_count(text, detail_level)

    sentences_count = max(1, min(sentences_count, len(document.sentences)))

    stemmer = Stemmer("english")
    lexrank = LexRankSummarizer(stemmer)
    lexrank.stop_words = get_stop_words("english")

    summary = lexrank(document, sentences_count)

    result = " ".join(str(sentence) for sentence in summary)

    return (
        "Here you go! \n" + result if result else "LexRank generated an empty summary."
    )


if __name__ == "__main__":
    thing = input("Enter the text: ")

    print(summarizer(thing, ""))
