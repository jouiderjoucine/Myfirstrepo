import stanza
import requests
from bs4 import BeautifulSoup

# Initialize the AI pipeline (Keep it light with just 'tokenize')
nlp = stanza.Pipeline('zh-hans', processors='tokenize', use_gpu=False)

def extract_clean_sentences(url, target_chars):
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        r = requests.get(url, headers=headers, timeout=10)
        r.encoding = r.apparent_encoding
        soup = BeautifulSoup(r.text, 'html.parser')
    except Exception as e:
        return [f"Connection error: {e}"]

    # 1. INTELLIGENT FILTERING:
    # Instead of just <p>, we look for common news container tags.
    # We strip out scripts and styles first to avoid "hidden" text.
    for element in soup(['script', 'style', 'nav', 'footer']):
        element.decompose()

    # Find text in common news areas
    potential_text = soup.find_all(['p', 'h1', 'h2', 'h3', 'li', 'a'])
    
    unique_sentences = set()
    target_set = set(target_chars.split())

    for item in potential_text:
        chunk = item.get_text().strip()
        # Only process chunks that look like real content (not just 1-2 words)
        if len(chunk) < 4:
            continue
            
        # 2. AI SEGMENTATION:
        # We process each chunk separately so the AI doesn't get overwhelmed
        doc = nlp(chunk)
        for sentence in doc.sentences:
            text = sentence.text.strip()
            
            # 3. CHARACTER MATCHING:
            if any(char in text for char in target_set):
                # Clean up internal extra spaces/newlines
                clean_text = " ".join(text.split())
                unique_sentences.add(clean_text)

    return sorted(list(unique_sentences), key=len)

# --- Config ---
chars = "为 伟 伪 位 卫 危 味 唯 喂 围 委 威 巍 微 惟 慰 未 潍 炜 纬 维 葳 薇 谓 违 韦"
url = "https://www.chinanews.com.cn/"

results = extract_clean_sentences(url, chars)

print(f"\n--- Found {len(results)} Clean Sentences ---\n")
for i, s in enumerate(results, 1):
    print(f"{i}. {s}")
