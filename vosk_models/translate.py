import pandas as pd
from googletrans import Translator

# Load words
with open("asl_words.txt", "r", encoding="utf-8") as f:
    words = [w.strip() for w in f.readlines() if w.strip()]

translator = Translator()

data = []

for word in words:
    try:
        tamil = translator.translate(word, src='en', dest='ta').text
        data.append([word, tamil])
        print(word, "->", tamil)
    except:
        data.append([word, ""])

df = pd.DataFrame(data, columns=["english","tamil"])

df.to_csv("eng_tamil_dataset.csv", index=False, encoding="utf-8")

print("Dataset created:", len(df))