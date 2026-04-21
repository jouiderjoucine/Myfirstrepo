import requests
from bs4 import BeautifulSoup
import hanlp

# 1. Load a pre-trained CNN/BERT model for Chinese Sentence Segmentation
# This model is "intelligent" because it understands context.
tokenizer = hanlp.load(hanlp.pretrained.eos.CTB8_EOS_BERT_SMALL)

def ai_extract_chinese(url, target_chars):
    headers = {'User-Agent': 'Mozilla/5.0'}
    r = requests.get(url, headers=headers)
    r.encoding = r.apparent_encoding
    
    # 2. Extract only meaningful text (skipping scripts/navbars)
    soup = BeautifulSoup(r.text, 'html.parser')
    # Focus on paragraph tags where actual news content lives
    text_blocks = [p.get_text() for p in soup.find_all('p') if len(p.get_text()) > 10]
    combined_text = " ".join(text_blocks)

    # 3. AI Sentence Boundary Detection
    sentences = tokenizer(combined_text)

    # 4. Intelligent Filtering
    target_set = set(target_chars.split())
    # Use a list comprehension to keep sentences containing your characters
    matched = [s.strip() for s in sentences if any(c in s for c in target_set)]
    
    return list(set(matched)) # Deduplicate

chars = "为 伟 伪 位 卫 危 味 唯 喂 围 委 威 巍 微 惟 慰 未 潍 炜 纬 维 葳 薇 谓 违 韦"
results = ai_extract_chinese("https://www.chinanews.com.cn/", chars)

for i, sent in enumerate(results, 1):
    print(f"{i}. {sent}")
