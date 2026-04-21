import spacy
import requests
from bs4 import BeautifulSoup

# Load the Chinese NLP model
nlp = spacy.load("zh_core_web_sm")

def extract_with_spacy(url, characters):
    # Fetch content
    response = requests.get(url)
    response.encoding = 'utf-8'
    soup = BeautifulSoup(response.text, 'html.parser')
    raw_text = soup.get_text(separator=' ', strip=True)

    # The "AI" part: spaCy processes the text into a 'Doc' object 
    # and automatically identifies sentence boundaries using its internal model.
    doc = nlp(raw_text)
    
    target_set = set(characters.split())
    matches = []

    for sent in doc.sents:
        sentence_text = sent.text.strip()
        if any(char in sentence_text for char in target_set):
            matches.append(sentence_text)
            
    return list(set(matches))

chars = "为 伟 伪 位 卫 危 味 唯 喂 围 委 威 巍 微 惟 慰 未 潍 炜 纬 维 葳 薇 谓 违 韦"
data = extract_with_spacy("https://www.chinanews.com.cn/", chars)
print(data)
