# Token-count control for the Pidgin paper. Paste into ONE Colab cell and run.
# No GPU needed (tokenizers only). Takes about 2 minutes.
# The two Llama models are gated: run `from huggingface_hub import login; login()` first
# and paste your Hugging Face token into the box that appears (never into a chat).

!pip -q install transformers sentencepiece
import json, requests, statistics as st
import pandas as pd
from transformers import AutoTokenizer

MODELS = {
    "Qwen2.5 1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen2.5 7B":   "Qwen/Qwen2.5-7B-Instruct",
    "Llama 3.2 3B": "meta-llama/Llama-3.2-3B-Instruct",
    "Llama 3.1 8B": "meta-llama/Llama-3.1-8B-Instruct",
    "OLMo 2 7B":    "allenai/OLMo-2-1124-7B-Instruct",
}
URL = "https://raw.githubusercontent.com/Lord-Shax/Salecta/main/data/items.jsonl"
items = [json.loads(l) for l in requests.get(URL).text.splitlines() if l.strip()]
items = [it for it in items if it.get("status") == "validated"]
print(len(items), "validated items")   # should print 60

rows, summary = [], []
for name, mid in MODELS.items():
    tok = AutoTokenizer.from_pretrained(mid)
    n = {f: [] for f in ("en", "pcm", "cs")}
    for it in items:
        for f in n:
            k = len(tok(it["variants"][f], add_special_tokens=False)["input_ids"])
            n[f].append(k)
            rows.append({"model": name, "item_id": it["id"], "split": it["split"], "form": f,
                         "tokens": k, "words": len(it["variants"][f].split())})
    summary.append({"model": name,
                    "EN tokens": round(st.mean(n["en"]), 1),
                    "PCM tokens": round(st.mean(n["pcm"]), 1),
                    "CS tokens": round(st.mean(n["cs"]), 1),
                    "PCM / EN": round(st.mean(n["pcm"]) / st.mean(n["en"]), 2),
                    "CS / EN": round(st.mean(n["cs"]) / st.mean(n["en"]), 2)})

df = pd.DataFrame(rows)
df["tokens_per_word"] = df["tokens"] / df["words"]
print(pd.DataFrame(summary).to_string(index=False))
print("\nTokens per word, averaged over models:")
print(df.groupby("form")["tokens_per_word"].mean().round(2).to_string())
df.to_csv("token_counts.csv", index=False)
print("\nSaved token_counts.csv: download it (folder icon on the left) and attach it in the chat.")
