import json
import urllib.parse
import urllib.request


def dictionary(wordStr: str, prompt: str):
    response: str = ""
    
    url = (
        f"https://api.dictionaryapi.dev/api/v2/entries/en/{urllib.parse.quote(wordStr)}"
    )

    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    )

    with urllib.request.urlopen(request, timeout=10) as result:
        data = json.loads(result.read().decode("utf-8"))

    word = data[0]

    # Part of speech
    response += f"{wordStr} ("
    pos: list = []
    for meaning in word["meanings"]:
        pos.append(meaning["partOfSpeech"])
        
    response += f"{', '.join(pos)})\n"

    # Meanings
    response += "Meanings: \n"
    for i, meaning in enumerate(word["meanings"], start=1):
        response += f"\n  {i}. ({meaning['partOfSpeech']})"

        for definition in meaning["definitions"]:
            response += f"\n     - {definition['definition']}"
    response += "\n"

    # Examples
    response += "Examples: \n"
    for i, meaning in enumerate(word["meanings"], start=1):
        response += f"\n  {i}. ({meaning['partOfSpeech']})"

        for definition in meaning["definitions"]:
            if "example" in definition:
                response += f"\n     - {definition['example']}"
    response += "\n"

    # Synonyms and Antonyms
    synonyms: list = []
    antonyms: list = []

    for meaning in word["meanings"]:
        for definition in meaning["definitions"]:
            if definition["synonyms"]:
                for synonym in definition["synonyms"]:
                    synonyms.append(synonym)
            if definition["antonyms"]:
                for antonym in definition["antonyms"]:
                    antonym.append(antonym)

    if (len(synonyms) > 0):
        response += f"Synonyms: {', '.join(synonyms)}"
    if (len(antonyms) > 0):
        response += f"Antonyms: {', '.join(antonyms)}"

    return response


if __name__ == "__main__":
    thing = input("Enter the word: ")

    print(dictionary(thing, ""))
