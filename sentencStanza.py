import stanza
import requests
from bs4 import BeautifulSoup

# 1. Download and initialize the Chinese AI pipeline
# 'lemma' and 'pos' are added to help the AI understand the grammar better
stanza.download('zh-hans') 
nlp = stanza.Pipeline('zh-hans', processors='tokenize')

def extract_sentences_ai(url, target_chars):
    # Fetch content
    headers = {'User-Agent': 'Mozilla/5.0'}
    r = requests.get(url, headers=headers)
    r.encoding = r.apparent_encoding
    
    # Clean HTML
    soup = BeautifulSoup(r.text, 'html.parser')
    # We only take text from paragraphs to ensure we get narrative sentences
    text = " ".join([p.get_text() for p in soup.find_all('p')])

    # 2. Run the AI Pipeline
    # This doesn't just look for dots; it uses a neural model to "see" sentences
    doc = nlp(text)
    
    target_set = set(target_chars.split())
    results = []

    # 3. Iterate through detected sentences
    for sentence in doc.sentences:
        sent_text = sentence.text
        if any(char in sent_text for char in target_set):
            results.append(sent_text.strip())
            
    return list(set(results))

# --- Run ---
chars = "为 伟 伪 位 卫 危 味 唯 喂 围 委 威 巍 微 惟 慰 未 潍 炜 纬 维 葳 薇 谓 违 韦"
url = "https://www.chinanews.com.cn/"

found = extract_sentences_ai(url, chars)

print(f"AI identified {len(found)} sentences:")
for i, s in enumerate(found, 1):
    print(f"{i}. {s}")
