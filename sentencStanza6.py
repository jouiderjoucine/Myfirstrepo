import stanza
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# Initialize with Dependency Parsing
nlp = stanza.Pipeline('zh-hans', processors='tokenize,pos,lemma,depparse', use_gpu=False)

def get_clauses_from_url(url, target_set):
    try:
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5)
        r.encoding = r.apparent_encoding
        soup = BeautifulSoup(r.text, 'html.parser')
        
        # We only want real text (paragraphs)
        texts = [p.get_text().strip() for p in soup.find_all(['p', 'h1', 'h2'])]
        clauses = set()

        for text in texts:
            if len(text) < 10: continue
            doc = nlp(text)
            for sent in doc.sentences:
                current_clause = []
                for word in sent.words:
                    current_clause.append(word.text)
                    # Split at comma, semicolon, or sentence end
                    if word.upos == 'PUNCT' and word.text in ['，', '；', '：', '。']:
                        clause_str = "".join(current_clause).strip('，；：。')
                        if any(char in clause_str for char in target_set) and len(clause_str) > 4:
                            clauses.add(clause_str)
                        current_clause = []
        return clauses
    except:
        return set()

# --- CONFIG ---
base_url = "https://www.chinanews.com.cn/"
target_chars = "为 伟 伪 位 卫 危 味 唯 喂 围 委 威 巍 微 惟 慰 未 潍 炜 纬 维 葳 薇 谓 违 韦"
char_list = target_chars.split()
target_set = set(char_list)

# 1. Find article links
main_soup = BeautifulSoup(requests.get(base_url).text, 'html.parser')
links = [urljoin(base_url, a['href']) for a in main_soup.find_all('a', href=True) if '/gn/' in a['href'] or '/gj/' in a['href']]

# 2. Extract from first 5 articles
all_found_clauses = set()
for link in links[:20]:
    print(f"Analyzing clauses in: {link}")
    all_found_clauses.update(get_clauses_from_url(link, target_set))

# 3. Group and Display
organized = {char: [] for char in char_list}
for c_text in all_found_clauses:
    for char in char_list:
        if char in c_text:
            organized[char].append(c_text)

print("\n--- CLAUSE-LEVEL RESULTS ---")
for char, results in organized.items():
    if results:
        print(f"\n【 {char} 】:")
        for i, r in enumerate(list(set(results))[:5], 1):
            print(f"  {i}. {r}")
