import stanza
import requests
from bs4 import BeautifulSoup

# Initialize with full linguistic analysis
nlp = stanza.Pipeline('zh-hans', processors='tokenize,pos,lemma,depparse', use_gpu=False)

def extract_intelligent_clauses(url, target_chars):
    headers = {'User-Agent': 'Mozilla/5.0'}
    r = requests.get(url, headers=headers)
    r.encoding = r.apparent_encoding
    soup = BeautifulSoup(r.text, 'html.parser')
    
    # Target news paragraphs and headlines
    text_blocks = [tag.get_text().strip() for tag in soup.find_all(['p', 'h1', 'h2'])]
    target_set = set(target_chars.split())
    clauses_by_char = {c: set() for c in target_chars.split()}

    for block in text_blocks:
        if len(block) < 8: continue
        
        doc = nlp(block)
        for sent in doc.sentences:
            # We split the sentence into segments based on punctuation
            # These segments are the "candidates" for clauses
            segments = []
            current_segment = []
            
            for word in sent.words:
                current_segment.append(word.text)
                # Split at common clause boundaries: commas, semicolons, colons
                if word.upos == 'PUNCT' and word.text in ['，', '；', '：', '。', '！', '？']:
                    segments.append("".join(current_segment).strip('，；：。！？ '))
                    current_segment = []
            
            # Add the last segment if it exists
            if current_segment:
                segments.append("".join(current_segment).strip('，；：。！？ '))

            # Filter and categorize segments (Clauses)
            for seg in segments:
                if len(seg) > 3: # Ignore tiny fragments
                    for char in target_set:
                        if char in seg:
                            clauses_by_char[char].add(seg)
                    
    return clauses_by_char

# --- Run ---
url = "https://www.chinanews.com.cn/"
chars = "为 伟 伪 位 卫 危 味 唯 喂 围 委 威 巍 微 惟 慰 未 潍 炜 纬 维 葳 薇 谓 违 韦"
results = extract_intelligent_clauses(url, chars)

print("\n--- RESULTS BY CHARACTER (CLAUSE LEVEL) ---")
for char, clauses in results.items():
    if clauses:
        print(f"\n【 {char} 】:")
        for i, c in enumerate(list(clauses)[:10], 1):
            print(f"  {i}. {c}")
